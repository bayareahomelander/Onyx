"""Model-owned CUDA-graph decoding for FP16 Qwen2 and Qwen3 drafts (default; eager opts out).

The draft only proposes tokens and the target verifies every one, so this
backend changes speed, never output. Each draft step of one or two tokens
replays one CUDA graph that reads the model's own weights: fewer kernels than
the ordinary forward, a VRAM-bounded static KV cache, attention over only the
256-token chunks in use, optional fused QKV projections, and optional Triton
fused kernels on Linux (falling back transparently to pure-PyTorch graphs).
Keeping `lm_head` outside the transformer body graph skips unused projections on
intermediate multi-token catch-up steps and enables sparse `lm_head` projections
on tight grammar states. Prompts are prefilled with the ordinary forward and
copied in.

One generation owns the static cache at a time. start() returns None while it
is owned, when the required length exceeds capacity, or for an unsupported
cache, and the caller keeps the ordinary dynamic cache.
"""

import gc
import math
import os
import threading
import time
import weakref

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen2 import modeling_qwen2 as qwen2
from transformers.models.qwen3 import modeling_qwen3 as qwen3

from onyx_cuda._draft_triton import triton_available
from onyx_cuda.device import graph_capture_setup
from onyx_cuda.masking import TokenMask, apply_grammar_mask

_lifecycle_lock = threading.RLock()
_warmup_streams: dict[torch.device, torch.cuda.Stream] = {}
_CHUNK = 256
_WIDTHS = (1, 2)
# Cap static draft KV and optional fused-QKV copies so larger-KV drafts (such as
# Qwen3-0.6B with 28 layers and 8 KV heads) stay comfortably within 22 GiB at 8K
# context alongside an 8B target and recovery graphs.
_MAX_STATIC_KV_BYTES = 512 * 1024 * 1024
_MAX_FUSED_QKV_BYTES = 256 * 1024 * 1024
_SPARSE_LM_HEAD_MAX = 512


def resolve_draft_backend(value=None):
    value = value if value is not None else os.environ.get("ONYX_DRAFT_BACKEND", "graph")
    if value not in ("eager", "graph"):
        raise ValueError("ONYX_DRAFT_BACKEND must be eager or graph")
    return value


def _model_family(model):
    if type(model) is qwen2.Qwen2ForCausalLM:
        return "qwen2"
    if type(model) is qwen3.Qwen3ForCausalLM:
        return "qwen3"
    return None


def _unsupported_reason(model):
    family = _model_family(model)
    if family is None:
        return "requires a Qwen2 or Qwen3 causal LM draft"
    config = model.config
    if model.training or getattr(config, "rope_scaling", None) is not None or getattr(config, "hidden_act", None) != "silu":
        return "requires evaluation mode, default rotary embeddings, and full attention"
    if family == "qwen3":
        if (getattr(model.model, "has_sliding_layers", False)
                or any(kind != "full_attention" for kind in getattr(config, "layer_types", None) or ())):
            return "requires evaluation mode, default rotary embeddings, and full attention"
    else:
        if (getattr(config, "use_sliding_window", False)
                or any(kind != "full_attention" for kind in getattr(config, "layer_types", None) or ())):
            return "requires evaluation mode, default rotary embeddings, and full attention"
    heads = getattr(config, "num_attention_heads", 0)
    kv_heads = getattr(config, "num_key_value_heads", 0)
    head_dim = getattr(config, "head_dim", config.hidden_size // heads if heads else 0)
    if not heads or not kv_heads or heads % kv_heads != 0 or not head_dim or head_dim % 2 != 0:
        return "requires even head_dim and standard grouped-query attention"
    parameters = list(model.parameters())
    if not parameters:
        return "requires one CUDA device with FP16 weights"
    device = parameters[0].device
    if device.type != "cuda" or any(p.device != device or p.dtype != torch.float16 for p in parameters):
        return "requires one CUDA device with FP16 weights"
    return None


def _resolve_capacity(model, requested_capacity, device):
    """Align capacity to _CHUNK and bound static KV cache by free CUDA VRAM."""
    config = model.config
    aligned = max(_CHUNK, math.ceil(requested_capacity / _CHUNK) * _CHUNK)
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", config.hidden_size // heads)
    kv_bytes_per_token = 2 * config.num_hidden_layers * kv_heads * head_dim * 2
    if device.type != "cuda":
        return aligned
    free_bytes, _ = torch.cuda.mem_get_info(device)
    budget = min(_MAX_STATIC_KV_BYTES, free_bytes // 6)
    if aligned * kv_bytes_per_token > budget:
        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(device)
        budget = min(_MAX_STATIC_KV_BYTES, free_bytes // 6)
    if aligned * kv_bytes_per_token <= budget:
        return aligned
    capped = (budget // kv_bytes_per_token // _CHUNK) * _CHUNK
    return int(capped)


class GraphDraftCache:
    """Draft cache interface used by speculation: length, device, extend, crop."""

    supports_last_only = True
    supports_token_list = True

    def __init__(self, backend, length):
        self._backend = backend
        self._length = length
        self.released = False

    @property
    def length(self) -> int:
        return self._length

    @property
    def device(self):
        return self._backend.device

    def extend(self, model, input_ids, *, last_only: bool = False):
        return self._backend._extend(self, input_ids, last_only=last_only)

    def extend_token(self, model, input_ids) -> torch.Tensor:
        """Advance the draft cache and return the greedy next token ID on device."""
        return self._backend._extend_token(self, input_ids)

    def extend_token_and_prob(self, model, input_ids) -> tuple[int, float]:
        """Advance the draft cache and return (greedy_token_id, probability) in one sync."""
        return self._backend._extend_token_and_prob(self, input_ids)

    def extend_grammar_token(self, model, input_ids, choices) -> tuple[int, float]:
        """Advance the draft cache and return (valid_greedy_token_id, probability) in one sync."""
        return self._backend._extend_grammar_token(self, input_ids, choices)

    def crop(self, length: int) -> None:
        if length < 0 or length > self._length:
            raise ValueError(f"cache length must be between 0 and {self._length}")
        # Positions beyond the length are masked and rewritten before reuse.
        self._length = length

    def release(self) -> None:
        self._backend._release(self)


class GraphDraftBackend:
    def __init__(self, model, capacity, *, requested_capacity=None):
        self._model = weakref.ref(model)
        self._family = _model_family(model)
        config = model.config
        self.device = next(model.parameters()).device
        self._requested_capacity = requested_capacity if requested_capacity is not None else capacity
        self.capacity = max(_CHUNK, math.ceil(capacity / _CHUNK) * _CHUNK)
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.rms_norm_eps = getattr(config, "rms_norm_eps", 1e-6)
        self.layer_count = config.num_hidden_layers
        self._lock = threading.RLock()
        self._owner = None
        self._event = None
        self._graphs = {}
        self._head_prob_graphs = {}
        self._layers = []
        self._use_triton = False
        self._lm_head_external = True
        self._fused_qkv = False
        self._cos = self._sin = self._key_positions = self._final_norm = None
        self._ids = self._positions = self._offsets = None
        self._cpu_ids = None
        self._final_buf = self._logits_out = None
        self._triton_scratch = None
        self._event_recorded = False
        self.closed = False
        started = time.perf_counter()
        try:
            with graph_capture_setup(), torch.cuda.device(self.device), torch.inference_mode():
                want_triton = triton_available(self.head_dim)
                if want_triton:
                    try:
                        self._use_triton = True
                        self._allocate(model)
                        self._capture()
                    except Exception:
                        self._release_buffers()
                        self._use_triton = False
                        self._allocate(model)
                        self._capture()
                else:
                    self._allocate(model)
                    self._capture()
                torch.cuda.synchronize(self.device)
        except BaseException:
            self.close()
            raise
        self.setup_seconds = time.perf_counter() - started

    def _can_fuse_qkv(self, model) -> bool:
        layers = model.model.layers
        qkv_bytes = sum(
            (
                layer.self_attn.q_proj.weight.numel()
                + layer.self_attn.k_proj.weight.numel()
                + layer.self_attn.v_proj.weight.numel()
            ) * 2
            for layer in layers
        )
        if qkv_bytes > _MAX_FUSED_QKV_BYTES:
            return False
        if self.device.type != "cuda":
            return True
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        return qkv_bytes <= free_bytes // 8

    def _allocate(self, model):
        chunks, hk, d = self.capacity // _CHUNK, self.kv_heads, self.head_dim
        hq = self.heads
        is_qwen3 = self._family == "qwen3"
        self._fused_qkv = self._can_fuse_qkv(model)
        root_h = math.sqrt(self.hidden_size)
        root_d = math.sqrt(d)

        self._layers = []
        for layer in model.model.layers:
            attn = layer.self_attn
            entry = {
                "attention": attn,
                "mlp": layer.mlp,
                "input_norm_w": layer.input_layernorm.weight,
                "post_norm_w": layer.post_attention_layernorm.weight,
            }
            if self._fused_qkv:
                entry["qkv_weight"] = torch.cat(
                    (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight), dim=0
                ).contiguous()
                if attn.q_proj.bias is not None:
                    entry["qkv_bias"] = torch.cat(
                        (attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias), dim=0
                    ).contiguous()
                else:
                    entry["qkv_bias"] = None
            if self._use_triton:
                entry["keys"] = torch.zeros((hk, self.capacity, d), dtype=torch.float16, device=self.device)
                entry["values"] = torch.zeros((hk, self.capacity, d), dtype=torch.float16, device=self.device)
                if is_qwen3:
                    entry["q_norm_w"] = attn.q_norm.weight
                    entry["k_norm_w"] = attn.k_norm.weight
            else:
                entry["input_norm"] = (layer.input_layernorm.weight.float() * root_h).half()
                entry["post_norm"] = (layer.post_attention_layernorm.weight.float() * root_h).half()
                entry["keys"] = torch.zeros((chunks, hk, _CHUNK, d), dtype=torch.float16, device=self.device)
                entry["values"] = torch.zeros((chunks, hk, _CHUNK, d), dtype=torch.float16, device=self.device)
                if is_qwen3:
                    # Stack Q and K per-head norm weights so one _normalize call covers both.
                    entry["qk_norm"] = torch.cat(
                        (
                            attn.q_norm.weight.float().expand(hq, d),
                            attn.k_norm.weight.float().expand(hk, d),
                        ),
                        dim=0,
                    ).mul(root_d).half().contiguous()
            self._layers.append(entry)

        rotary = model.model.rotary_emb
        positions = torch.arange(self.capacity, device=self.device, dtype=torch.float32)
        angles = positions[:, None] * rotary.inv_freq.float()[None, :]
        angles = torch.cat((angles, angles), dim=-1)
        self._cos = (angles.cos() * rotary.attention_scaling).half().contiguous()
        if self._use_triton:
            self._sin = (angles.sin() * rotary.attention_scaling).half().contiguous()
            self._final_norm = model.model.norm.weight
            self._key_positions = None
            from onyx_cuda._draft_triton import cdiv, next_power_of_2

            part_splits = max(chunks, 4)
            vocab_size = model.config.vocab_size
            oneshot_k = self.hidden_size <= 2048
            lm_block_v = 8 if oneshot_k else 32
            lm_n_blks = cdiv(vocab_size, lm_block_v)
            self._triton_scratch = {
                "block_h": next_power_of_2(self.hidden_size),
                "block_o": next_power_of_2(hq * d),
                "oneshot_h": oneshot_k,
                "oneshot_o": (hq * d) <= 2048,
                "dummy_qknorm": torch.ones((d,), dtype=torch.float16, device=self.device),
                "part_out": torch.empty((max(_WIDTHS), hq, part_splits, d), dtype=torch.float32, device=self.device),
                "part_m": torch.empty((max(_WIDTHS), hq, part_splits), dtype=torch.float32, device=self.device),
                "part_l": torch.empty((max(_WIDTHS), hq, part_splits), dtype=torch.float32, device=self.device),
                "norm_buf": {w: torch.empty((w, self.hidden_size), dtype=torch.float16, device=self.device) for w in _WIDTHS},
                "qkv_buf": {w: torch.empty((w, (hq + 2 * hk) * d), dtype=torch.float16, device=self.device) for w in _WIDTHS},
                "q_buf": {w: torch.empty((w, hq, d), dtype=torch.float16, device=self.device) for w in _WIDTHS},
                "att_buf": {w: torch.empty((w, hq * d), dtype=torch.float16, device=self.device) for w in _WIDTHS},
                "act_buf": {w: torch.empty((w, self.intermediate_size), dtype=torch.float16, device=self.device) for w in _WIDTHS},
                "hidden_alt": {w: torch.empty((w, self.hidden_size), dtype=torch.float16, device=self.device) for w in _WIDTHS},
                "lm_block_v": lm_block_v,
                "lm_n_blks": lm_n_blks,
                "lm_max": torch.empty((lm_n_blks,), dtype=torch.float32, device=self.device),
                "lm_idx": torch.empty((lm_n_blks,), dtype=torch.int32, device=self.device),
                "lm_sum": torch.empty((lm_n_blks,), dtype=torch.float32, device=self.device),
                "lm_pair": torch.empty((2,), dtype=torch.float64, device=self.device),
            }
        else:
            # rotate_half(x) * sin == roll(x, d / 2) * [-sin_first_half, sin_second_half].
            sign = torch.cat((-torch.ones(d // 2), torch.ones(d // 2))).to(self.device)
            self._sin = (angles.sin() * rotary.attention_scaling * sign).half().contiguous()
            self._final_norm = (model.model.norm.weight.float() * root_h).half()
            self._key_positions = torch.arange(self.capacity, device=self.device)
            self._triton_scratch = None

        self._ids = {width: torch.zeros((width,), dtype=torch.long, device=self.device) for width in _WIDTHS}
        self._positions = {width: torch.zeros((width,), dtype=torch.long, device=self.device) for width in _WIDTHS}
        self._offsets = {width: torch.arange(width, device=self.device) for width in _WIDTHS}
        self._cpu_ids = torch.empty((max(_WIDTHS),), dtype=torch.long, pin_memory=(self.device.type == "cuda"))
        self._final_buf = {
            width: torch.empty((width, self.hidden_size), dtype=torch.float16, device=self.device)
            for width in _WIDTHS
        }
        self._logits_out = torch.empty((1, model.config.vocab_size), dtype=torch.float16, device=self.device)

    @staticmethod
    def _normalize(hidden, weight):
        norm = torch.linalg.vector_norm(hidden, dim=-1, keepdim=True, dtype=torch.float32)
        return (hidden / norm).half() * weight

    def _step_triton(self, chunks, width):
        from onyx_cuda._draft_triton import (
            cdiv,
            gemv_res_oneshot_kernel,
            gemv_silu_mul_kernel,
            gqa_decode_reduce_kernel,
            gqa_decode_reduce_small_kernel,
            gqa_decode_splitk_kernel,
            next_power_of_2,
            qknorm_rope_kv_kernel,
            rmsnorm_gemv_oneshot_kernel,
            rmsnorm_kernel,
            rmsnorm_silu_mul_oneshot_kernel,
        )

        model = self._model()
        hq, hk, d = self.heads, self.kv_heads, self.head_dim
        group = hq // hk
        is_qwen3 = self._family == "qwen3"
        ids, position = self._ids[width], self._positions[width]
        sc = self._triton_scratch
        block_h = sc["block_h"]
        block_o = sc["block_o"]
        oneshot_h = sc["oneshot_h"]
        oneshot_o = sc["oneshot_o"]
        norm_buf = sc["norm_buf"][width]
        qkv_buf = sc["qkv_buf"][width]
        q_buf = sc["q_buf"][width]
        att_buf = sc["att_buf"][width]
        act_buf = sc["act_buf"][width]
        hidden_alt = sc["hidden_alt"][width]
        dummy_qknorm = sc["dummy_qknorm"]
        part_out, part_m, part_l = sc["part_out"], sc["part_m"], sc["part_l"]
        inter = self.intermediate_size
        eps = self.rms_norm_eps
        qkv_n = (hq + 2 * hk) * d
        o_k = hq * d
        c_pow2 = max(16, next_power_of_2(chunks)) if chunks > 1 else 16
        gu_bn = 16 if width == 1 else 32
        o_bn = 8 if (width == 1 and o_k > 1024) else 4

        hidden = model.model.embed_tokens.weight.index_select(0, ids)
        for layer in self._layers:
            attention, mlp = layer["attention"], layer["mlp"]
            if self._fused_qkv and oneshot_h:
                bias = layer["qkv_bias"]
                has_bias = bias is not None
                rmsnorm_gemv_oneshot_kernel[(width, cdiv(qkv_n, 4))](
                    hidden,
                    layer["input_norm_w"],
                    layer["qkv_weight"],
                    bias if has_bias else dummy_qknorm,
                    qkv_buf,
                    hidden.stride(0),
                    layer["qkv_weight"].stride(0),
                    qkv_buf.stride(0),
                    qkv_n,
                    self.hidden_size,
                    eps,
                    has_bias,
                    4,
                    block_h,
                    num_warps=4,
                )
            else:
                rmsnorm_kernel[(width,)](
                    hidden, layer["input_norm_w"], norm_buf,
                    hidden.stride(0), norm_buf.stride(0), self.hidden_size, eps, block_h,
                )
                if self._fused_qkv:
                    bias = layer["qkv_bias"]
                    if bias is not None:
                        torch.addmm(bias, norm_buf, layer["qkv_weight"].t(), out=qkv_buf)
                    else:
                        torch.mm(norm_buf, layer["qkv_weight"].t(), out=qkv_buf)
                else:
                    for proj, start, end in (
                        (attention.q_proj, 0, hq * d),
                        (attention.k_proj, hq * d, (hq + hk) * d),
                        (attention.v_proj, (hq + hk) * d, (hq + 2 * hk) * d),
                    ):
                        if proj.bias is not None:
                            torch.addmm(proj.bias, norm_buf, proj.weight.t(), out=qkv_buf[:, start:end])
                        else:
                            torch.mm(norm_buf, proj.weight.t(), out=qkv_buf[:, start:end])
            qn = layer["q_norm_w"] if is_qwen3 else dummy_qknorm
            kn = layer["k_norm_w"] if is_qwen3 else dummy_qknorm
            keys, values = layer["keys"], layer["values"]
            qknorm_rope_kv_kernel[(width, hq + hk)](
                qkv_buf, qn, kn, self._cos, self._sin, position,
                q_buf, keys, values,
                hq, hk, d, d // 2, is_qwen3, eps,
                qkv_buf.stride(0), keys.stride(0),
            )
            if chunks == 1:
                gqa_decode_splitk_kernel[(width * hq, 4)](
                    q_buf, keys, values, position,
                    part_out, part_m, part_l,
                    attention.scaling, hq, group, d, _CHUNK // 4, 64,
                    keys.stride(0), values.stride(0),
                    part_out.stride(0), part_out.stride(1),
                    part_m.stride(0), part_m.stride(1),
                )
                gqa_decode_reduce_small_kernel[(width * hq,)](
                    part_out, part_m, part_l, att_buf,
                    hq, d, 4,
                    part_out.stride(0), part_out.stride(1),
                    part_m.stride(0), part_m.stride(1),
                )
            else:
                gqa_decode_splitk_kernel[(width * hq, chunks)](
                    q_buf, keys, values, position,
                    part_out, part_m, part_l,
                    attention.scaling, hq, group, d, _CHUNK, 64,
                    keys.stride(0), values.stride(0),
                    part_out.stride(0), part_out.stride(1),
                    part_m.stride(0), part_m.stride(1),
                )
                gqa_decode_reduce_kernel[(width * hq,)](
                    part_out, part_m, part_l, att_buf,
                    hq, d, chunks, c_pow2,
                    part_out.stride(0), part_out.stride(1),
                    part_m.stride(0), part_m.stride(1),
                )
            if oneshot_o and attention.o_proj.bias is None:
                gemv_res_oneshot_kernel[(width, cdiv(self.hidden_size, o_bn))](
                    att_buf,
                    attention.o_proj.weight,
                    hidden,
                    hidden_alt,
                    att_buf.stride(0),
                    attention.o_proj.weight.stride(0),
                    hidden_alt.stride(0),
                    self.hidden_size,
                    o_k,
                    o_bn,
                    block_o,
                    num_warps=4,
                )
                hidden = hidden_alt
            else:
                hidden = torch.addmm(hidden, att_buf, attention.o_proj.weight.t())
            if oneshot_h:
                rmsnorm_silu_mul_oneshot_kernel[(width, cdiv(inter, 4))](
                    hidden,
                    layer["post_norm_w"],
                    mlp.gate_proj.weight,
                    mlp.up_proj.weight,
                    act_buf,
                    hidden.stride(0),
                    mlp.gate_proj.weight.stride(0),
                    act_buf.stride(0),
                    inter,
                    self.hidden_size,
                    eps,
                    4,
                    block_h,
                    num_warps=4,
                )
            else:
                rmsnorm_kernel[(width,)](
                    hidden, layer["post_norm_w"], norm_buf,
                    hidden.stride(0), norm_buf.stride(0), self.hidden_size, eps, block_h,
                )
                gemv_silu_mul_kernel[(width, cdiv(inter, gu_bn))](
                    norm_buf, mlp.gate_proj.weight, mlp.up_proj.weight, act_buf,
                    norm_buf.stride(0), mlp.gate_proj.weight.stride(0), act_buf.stride(0),
                    inter, self.hidden_size, gu_bn, 128, num_warps=4,
                )
            hidden = torch.addmm(hidden, act_buf, mlp.down_proj.weight.t())
        final_buf = self._final_buf[width]
        rmsnorm_kernel[(width,)](
            hidden, self._final_norm, final_buf,
            hidden.stride(0), final_buf.stride(0), self.hidden_size, eps, block_h,
        )
        return final_buf

    def _run_triton_head_prob(self, width):
        from onyx_cuda._draft_triton import (
            lm_head_block_stats_kernel,
            lm_head_oneshot_stats_kernel,
            lm_head_reduce_kernel,
        )

        model = self._model()
        lm_head = model.lm_head
        sc = self._triton_scratch
        has_bias = lm_head.bias is not None
        bias_ptr = lm_head.bias if has_bias else sc["dummy_qknorm"]
        if sc["oneshot_h"]:
            lm_head_oneshot_stats_kernel[(sc["lm_n_blks"],)](
                self._final_buf[width][-1],
                lm_head.weight,
                bias_ptr,
                sc["lm_max"],
                sc["lm_idx"],
                sc["lm_sum"],
                model.config.vocab_size,
                self.hidden_size,
                has_bias,
                sc["lm_block_v"],
                sc["block_h"],
                num_warps=4,
            )
        else:
            lm_head_block_stats_kernel[(sc["lm_n_blks"],)](
                self._final_buf[width][-1],
                lm_head.weight,
                bias_ptr,
                sc["lm_max"],
                sc["lm_idx"],
                sc["lm_sum"],
                model.config.vocab_size,
                self.hidden_size,
                has_bias,
                sc["lm_block_v"],
                256,
                num_warps=4,
            )
        lm_head_reduce_kernel[(1,)](
            sc["lm_max"],
            sc["lm_idx"],
            sc["lm_sum"],
            sc["lm_pair"],
            sc["lm_n_blks"],
            1024,
            num_warps=4,
        )
        return sc["lm_pair"]

    def _step_pytorch(self, chunks, width):
        model = self._model()
        hq, hk, d = self.heads, self.kv_heads, self.head_dim
        is_qwen3 = self._family == "qwen3"
        ids, position = self._ids[width], self._positions[width]
        group, span, rows = hq // hk, chunks * _CHUNK, width * hq // hk
        hidden = model.model.embed_tokens.weight.index_select(0, ids)
        cos = self._cos.index_select(0, position)[:, None]
        sin = self._sin.index_select(0, position)[:, None]
        chunk = torch.div(position, _CHUNK, rounding_mode="floor")
        slot = position - chunk * _CHUNK
        mask = torch.where(self._key_positions[:span] <= position[:, None], 0.0, float("-inf")).half()
        if chunks == 1:
            mask = mask.view(1, width, 1, span).expand(hk, width, group, span).reshape(hk, rows, span)
        else:
            mask = (mask.view(width, chunks, 1, 1, _CHUNK).permute(1, 2, 0, 3, 4)
                    .expand(chunks, hk, width, group, _CHUNK).reshape(chunks * hk, rows, _CHUNK))
        for layer in self._layers:
            attention, mlp = layer["attention"], layer["mlp"]
            normalized = self._normalize(hidden, layer["input_norm"])
            if self._fused_qkv:
                bias = layer["qkv_bias"]
                if bias is not None:
                    qkv = torch.addmm(bias, normalized, layer["qkv_weight"].t())
                else:
                    qkv = normalized @ layer["qkv_weight"].t()
            else:
                qkv = torch.empty((width, (hq + 2 * hk) * d), dtype=torch.float16, device=self.device)
                for projection, start, end in (
                    (attention.q_proj, 0, hq * d),
                    (attention.k_proj, hq * d, (hq + hk) * d),
                    (attention.v_proj, (hq + hk) * d, (hq + 2 * hk) * d),
                ):
                    if projection.bias is not None:
                        torch.addmm(projection.bias, normalized, projection.weight.t(), out=qkv[:, start:end])
                    else:
                        torch.mm(normalized, projection.weight.t(), out=qkv[:, start:end])
            qk = qkv[:, :(hq + hk) * d].view(width, hq + hk, d)
            if is_qwen3:
                qk = self._normalize(qk, layer["qk_norm"])
            qk = torch.addcmul(qk * cos, qk.roll(d // 2, dims=-1), sin)
            layer["keys"][chunk, :, slot] = qk[:, hq:]
            layer["values"][chunk, :, slot] = qkv[:, (hq + hk) * d:].view(width, hk, d)
            if chunks == 1:
                keys = layer["keys"][0]
                values = layer["values"][0]
                query = qk[:, :hq].view(width, hk, group, d).transpose(0, 1).reshape(hk, rows, d)
                scores = torch.baddbmm(mask, query, keys.transpose(1, 2), alpha=attention.scaling)
                probabilities = torch.softmax(scores, dim=-1)
                attended = torch.bmm(probabilities, values).view(hk, width, group * d).transpose(0, 1).reshape(width, hq * d)
            else:
                keys = layer["keys"][:chunks].view(chunks * hk, _CHUNK, d)
                values = layer["values"][:chunks].view(chunks * hk, _CHUNK, d)
                query = (qk[:, :hq].view(width, hk, group, d).transpose(0, 1).reshape(1, hk, rows, d)
                         .expand(chunks, hk, rows, d).reshape(chunks * hk, rows, d))
                scores = torch.baddbmm(mask, query, keys.transpose(1, 2), alpha=attention.scaling)
                scores = scores.view(chunks, hk, rows, _CHUNK).permute(1, 2, 0, 3).reshape(hk, rows, span)
                probabilities = torch.softmax(scores, dim=-1)
                probabilities = probabilities.view(hk, rows, chunks, _CHUNK).permute(2, 0, 1, 3)
                attended = torch.bmm(probabilities.reshape(chunks * hk, rows, _CHUNK), values)
                attended = attended.view(chunks, hk, width, group * d).sum(0).transpose(0, 1).reshape(width, hq * d)
            hidden = torch.addmm(hidden, attended, attention.o_proj.weight.t())
            normalized = self._normalize(hidden, layer["post_norm"])
            gate = normalized @ mlp.gate_proj.weight.t()
            up = normalized @ mlp.up_proj.weight.t()
            hidden = torch.addmm(hidden, F.silu(gate) * up, mlp.down_proj.weight.t())
        final_buf = self._final_buf[width]
        final_buf.copy_(self._normalize(hidden, self._final_norm))
        return final_buf

    def _step(self, chunks, width):
        if self._use_triton:
            return self._step_triton(chunks, width)
        return self._step_pytorch(chunks, width)

    def _capture(self):
        stream = _warmup_streams.get(self.device)
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            _warmup_streams[self.device] = stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        max_chunks = self.capacity // _CHUNK
        warmup_chunks = (1,) if max_chunks == 1 else (1, 2, max_chunks)
        with torch.cuda.stream(stream):
            for width in _WIDTHS:
                for chunks in warmup_chunks:
                    for _ in range(2):
                        self._step(chunks, width)
                if self._use_triton:
                    for _ in range(2):
                        self._run_triton_head_prob(width)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        pool = None
        for width in _WIDTHS:
            for chunks in range(1, max_chunks + 1):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    out = self._step(chunks, width)
                pool = graph.pool()
                self._graphs[width, chunks] = graph, out
            if self._use_triton:
                head_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(head_graph, pool=pool):
                    pair_out = self._run_triton_head_prob(width)
                pool = head_graph.pool()
                self._head_prob_graphs[width] = head_graph, pair_out

    def _supports(self, past_key_values):
        return (type(past_key_values) is DynamicCache and not past_key_values.offloading
                and len(past_key_values.layers) == self.layer_count
                and all(type(layer) is DynamicLayer and layer.keys is not None
                        and layer.keys.shape[:2] == (1, self.kv_heads) and layer.keys.shape[-1] == self.head_dim
                        and layer.keys.dtype == torch.float16 and layer.keys.device == self.device
                        for layer in past_key_values.layers))

    def _fence(self):
        if self._event is not None and getattr(self, "_event_recorded", True):
            torch.cuda.current_stream(self.device).wait_event(self._event)

    def _record(self):
        if self._event is None:
            self._event = torch.cuda.Event()
        self._event.record(torch.cuda.current_stream(self.device))
        self._event_recorded = True

    def start(self, past_key_values, required_length):
        """Copy a prefilled dynamic cache into the static cache and return its owner."""
        with self._lock:
            owner = self._owner() if self._owner is not None else None
            if (self.closed or (owner is not None and not owner.released)
                    or required_length > self.capacity or not self._supports(past_key_values)):
                return None
            length = past_key_values.get_seq_length()
            if length > required_length:
                return None
            with torch.cuda.device(self.device), torch.inference_mode():
                self._fence()
                if getattr(self, "_use_triton", False):
                    for layer, source in zip(self._layers, past_key_values.layers):
                        layer["keys"][:, :length] = source.keys[0, :, :length]
                        layer["values"][:, :length] = source.values[0, :, :length]
                else:
                    for layer, source in zip(self._layers, past_key_values.layers):
                        for start in range(0, length, _CHUNK):
                            end = min(start + _CHUNK, length)
                            layer["keys"][start // _CHUNK, :, :end - start] = source.keys[0, :, start:end]
                            layer["values"][start // _CHUNK, :, :end - start] = source.values[0, :, start:end]
                self._record()
            cache = GraphDraftCache(self, length)
            self._owner = weakref.ref(cache)
            return cache

    def _validate_extend_args(self, cache, input_ids) -> int:
        if self.closed or self._owner is None or self._owner() is not cache or cache.released:
            raise RuntimeError("Draft graph cache is no longer active")
        if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1
                or input_ids.device != self.device or input_ids.dtype != torch.long):
            raise ValueError("draft graph decoding requires one sequence of token IDs on the draft device")
        width = input_ids.shape[1]
        if cache.length + width > self.capacity:
            raise ValueError("draft graph cache capacity exceeded")
        return width

    def _project_last_row(self, hidden_row: torch.Tensor) -> torch.Tensor:
        lm_head = self._model().lm_head
        if lm_head.bias is None:
            torch.mm(hidden_row, lm_head.weight.t(), out=self._logits_out)
        else:
            torch.addmm(lm_head.bias, hidden_row, lm_head.weight.t(), out=self._logits_out)
        return self._logits_out

    def _project_rows(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        # Project row-by-row with M=1 so last_only=False matches last_only=True bitwise.
        if hidden_rows.shape[0] == 1:
            return self._project_last_row(hidden_rows).clone()
        return torch.cat(
            [self._project_last_row(hidden_rows[i:i + 1]).clone() for i in range(hidden_rows.shape[0])],
            dim=0,
        )

    def _extend(self, cache, input_ids, *, last_only: bool = False):
        with self._lock, torch.cuda.device(self.device), torch.inference_mode():
            width = self._validate_extend_args(cache, input_ids)
            external_head = getattr(self, "_lm_head_external", False)
            self._fence()
            rows = []
            offset = 0
            while offset < width:
                step = 2 if width - offset >= 2 else 1
                position = cache.length + offset
                graph, out = self._graphs[step, (position + step - 1) // _CHUNK + 1]
                self._ids[step].copy_(input_ids[0, offset:offset + step])
                torch.add(self._offsets[step], position, out=self._positions[step])
                graph.replay()
                is_last_chunk = offset + step == width
                if external_head:
                    if last_only:
                        if is_last_chunk:
                            rows.append(self._project_last_row(out[-1:]).clone())
                    else:
                        rows.append(self._project_rows(out))
                else:
                    if last_only:
                        if is_last_chunk:
                            rows.append(out[-1:].clone())
                    else:
                        rows.append(out.clone())
                offset += step
            self._record()
            cache._length += width
            if last_only:
                return rows[-1]
            return torch.cat(rows).unsqueeze(0)

    def _replay_to_last(self, cache, input_ids):
        # Fast path for short Python sequences (avoids per-step CUDA tensor alloc).
        if not isinstance(input_ids, torch.Tensor):
            if self.closed or self._owner is None or self._owner() is not cache or cache.released:
                raise RuntimeError("Draft graph cache is no longer active")
            width = len(input_ids)
            if width < 1:
                raise ValueError("draft graph decoding requires one sequence of token IDs on the draft device")
            if cache.length + width > self.capacity:
                raise ValueError("draft graph cache capacity exceeded")
            cpu_ids = self._cpu_ids
            if cpu_ids is not None and width <= cpu_ids.shape[0]:
                self._fence()
                position = cache.length
                graph, out = self._graphs[width, (position + width - 1) // _CHUNK + 1]
                for i in range(width):
                    cpu_ids[i] = input_ids[i]
                self._ids[width].copy_(cpu_ids[:width], non_blocking=True)
                torch.add(self._offsets[width], position, out=self._positions[width])
                graph.replay()
                return width, out, width
            input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        width = self._validate_extend_args(cache, input_ids)
        self._fence()
        offset = 0
        out = None
        last_step = 1
        while offset < width:
            step = 2 if width - offset >= 2 else 1
            position = cache.length + offset
            graph, out = self._graphs[step, (position + step - 1) // _CHUNK + 1]
            self._ids[step].copy_(input_ids[0, offset:offset + step])
            torch.add(self._offsets[step], position, out=self._positions[step])
            graph.replay()
            last_step = step
            offset += step
        return width, out, last_step

    def _extend_token(self, cache, input_ids) -> torch.Tensor:
        """Replay draft graph(s) and compute argmax directly without cloning logits."""
        with self._lock, torch.cuda.device(self.device), torch.inference_mode():
            width, out, _ = self._replay_to_last(cache, input_ids)
            if getattr(self, "_lm_head_external", False):
                logits = self._project_last_row(out[-1:])
            else:
                logits = out[-1:]
            token_id = logits.argmax(dim=-1)
            self._record()
            cache._length += width
            return token_id

    def _extend_token_and_prob(self, cache, input_ids) -> tuple[int, float]:
        """Replay draft graph(s) and return (greedy_token_id, probability) in one sync."""
        with self._lock, torch.cuda.device(self.device), torch.inference_mode():
            width, out, last_step = self._replay_to_last(cache, input_ids)
            head_entry = getattr(self, "_head_prob_graphs", {}).get(last_step)
            if head_entry is not None:
                head_graph, pair_out = head_entry
                head_graph.replay()
                tok_f, prob_f = pair_out.tolist()
            else:
                if getattr(self, "_lm_head_external", False):
                    logits = self._project_last_row(out[-1:])[0]
                else:
                    logits = out[-1]
                lf = logits.float()
                max_val, token_idx = lf.max(dim=-1)
                prob = torch.exp(max_val - torch.logsumexp(lf, dim=-1))
                tok_f, prob_f = torch.stack((token_idx.double(), prob.double())).tolist()
            self._record()
            cache._length += width
            return int(tok_f), float(prob_f)

    def _extend_grammar_token(self, cache, input_ids, choices) -> tuple[int, float]:
        """Replay draft graph(s), using sparse lm_head when few tokens are valid."""
        with self._lock, torch.cuda.device(self.device), torch.inference_mode():
            width, out, _ = self._replay_to_last(cache, input_ids)
            external_head = getattr(self, "_lm_head_external", False)
            sparse_ids = None
            if external_head:
                if isinstance(choices, TokenMask):
                    if choices.valid_ids is not None and choices.count <= _SPARSE_LM_HEAD_MAX:
                        sparse_ids = choices.valid_ids
                elif len(choices) <= _SPARSE_LM_HEAD_MAX:
                    sparse_ids = torch.tensor(choices, dtype=torch.long, device=self.device)
            if sparse_ids is not None:
                lm_head = self._model().lm_head
                w_sub = lm_head.weight.index_select(0, sparse_ids)
                scores = torch.mm(out[-1:], w_sub.t())[0]
                if lm_head.bias is not None:
                    scores = scores + lm_head.bias.index_select(0, sparse_ids)
                sf = scores.float()
                max_val, rel_idx = sf.max(dim=-1)
                prob = torch.exp(max_val - torch.logsumexp(sf, dim=-1))
                token_idx = sparse_ids[rel_idx]
            else:
                logits = self._project_last_row(out[-1:]) if external_head else out[-1:]
                masked = apply_grammar_mask(logits, choices)[0].float()
                max_val, token_idx = masked.max(dim=-1)
                prob = torch.exp(max_val - torch.logsumexp(masked, dim=-1))
            tok_f, prob_f = torch.stack((token_idx.double(), prob.double())).tolist()
            self._record()
            cache._length += width
            return int(tok_f), float(prob_f)

    def _release(self, cache):
        with self._lock:
            cache.released = True
            if self._owner is not None and self._owner() is cache:
                self._owner = None

    def _release_buffers(self):
        self._graphs.clear()
        self._head_prob_graphs.clear()
        self._layers = []
        self._cos = self._sin = self._key_positions = self._final_norm = None
        self._ids = self._positions = self._offsets = None
        self._cpu_ids = None
        self._final_buf = self._logits_out = None
        self._triton_scratch = None
        self._event_recorded = False

    def close(self):
        with self._lock:
            if self.closed:
                return
            self.closed = True
            if self._event is not None:
                self._event.synchronize()
            self._release_buffers()
            self._event = None


def close_draft_backend(model):
    with _lifecycle_lock:
        backend = getattr(model, "_onyx_draft_backend", None)
        if backend is not None:
            backend.close()
            delattr(model, "_onyx_draft_backend")


def draft_backend_status(model, configuration):
    backend = getattr(model, "_onyx_draft_backend", None)
    if configuration["active"] == "graph" and (backend is None or backend.closed):
        return {**configuration, "active": "eager", "reason": "draft graph backend was closed"}
    return dict(configuration)


def prepare_draft_backend(model, mode="graph", *, capacity=8192):
    """Explicit setup once per loaded draft; unsupported drafts remain eager.

    capacity is the longest prompt-plus-output length decoded with graphs;
    longer generations use the ordinary cache. Static KV cache capacity may be
    capped to fit within available CUDA VRAM. Weights and configuration must
    remain unchanged until this backend is closed. Setup failures propagate
    after releasing partially built graphs.
    """
    with _lifecycle_lock:
        mode = resolve_draft_backend(mode)
        existing = getattr(model, "_onyx_draft_backend", None)
        if mode == "eager":
            close_draft_backend(model)
            return {"requested": mode, "active": "eager", "setup_seconds": 0.0}
        reason = _unsupported_reason(model)
        if reason:
            close_draft_backend(model)
            return {"requested": mode, "active": "eager", "reason": reason, "setup_seconds": 0.0}
        if existing is not None:
            req_cap = getattr(existing, "_requested_capacity", existing.capacity)
            if existing.closed or (existing.capacity < capacity and req_cap < capacity):
                close_draft_backend(model)
                existing = None
        if existing is None:
            effective = capacity
            if hasattr(model, "config") and hasattr(model, "parameters"):
                params = list(model.parameters())
                if params:
                    effective = _resolve_capacity(model, capacity, params[0].device)
            if effective < _CHUNK:
                close_draft_backend(model)
                return {
                    "requested": mode,
                    "active": "eager",
                    "reason": "insufficient free CUDA VRAM for draft graph cache",
                    "setup_seconds": 0.0,
                }
            try:
                existing = GraphDraftBackend(model, effective, requested_capacity=capacity)
            except TypeError:
                # Support monkeypatched test doubles expecting (model, capacity).
                existing = GraphDraftBackend(model, effective)
            model._onyx_draft_backend = existing
        status = {
            "requested": mode,
            "active": "graph",
            "capacity": existing.capacity,
            "setup_seconds": existing.setup_seconds,
        }
        return status
