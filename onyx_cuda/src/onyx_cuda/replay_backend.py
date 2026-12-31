"""Model-owned exact-block numerical recovery for Qwen2 and Qwen3 CUDA targets.

Supported modes (ONYX_REPLAY_BACKEND):
- auto (default): enables CUDA-graph block recovery on any supported FP16 CUDA
  Qwen2/Qwen3 target after verifying bitwise equality against scalar 1-token
  decoding at startup; falls back to scalar recovery on OOM or verification
  mismatch.
- graph: requires graph recovery and fails startup if unavailable or unverified.
- scalar: disables graph recovery while keeping exact scalar recovery.
- off: explicit opt-in that disables canonical numerical recovery altogether
  (trades strict 1-ULP FP16 tie parity with target-only for zero replay cost).

At startup, GraphReplayBackend probes each distinct linear shape on the live
GPU: where tiled bmm matches scalar F.linear bitwise across core widths
(2, 3, 8) (e.g. Turing sm_75), it uses tiled-bmm inside per-layer stage CUDA
graphs only for the widths that pass probing (including 16 when 16 also passes);
otherwise (e.g. Ada sm_89) it uses exact M=1 linear loops across widths
(2, 3, 8, 16). Both strategies share in-graph norms, direct GQA SDPA with
long-context-probed zero-copy/FP32-bmm paths, and margin-guarded batched
lm_head (supporting both unconstrained and grammar-constrained history
recovery), and verify every enabled width bitwise end-to-end at startup.
Ordinary model forwards are never patched. Graph buffers are serialized across
callers/streams; output and cache state remain owned by each generation.
"""

import math
import os
import threading
import time
import weakref
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward, use_gqa_in_sdpa
from transformers.models.qwen2 import modeling_qwen2 as qwen2
from transformers.models.qwen3 import modeling_qwen3 as qwen3

from onyx_cuda.cache import CacheState, snapshot_cache
from onyx_cuda.device import graph_capture_setup
from onyx_cuda.masking import TokenMask
from onyx_cuda.prefill import prefill

_lifecycle_lock = threading.RLock()
_warmup_streams: dict[torch.device, torch.cuda.Stream] = {}
_REPLAY_WIDTHS = (2, 3, 8)
_STAGE_REPLAY_WIDTHS = (2, 3, 8, 16)
# A graph block holds one extra full KV copy while its trial cache is checked.
# With draft graphs also resident, longer contexts can exhaust VRAM on 22 GiB
# GPUs, so contexts beyond this bound fall back to scalar recovery.
_MAX_GRAPH_CONTEXT = 6144
# Conservative margin (in multiples of FP16 eps * max_abs) for trusting batched
# lm_head argmax during history verification; positions inside this margin are
# recomputed with exact M=1 scalar lm_head.
_LM_HEAD_SAFE_MARGIN_SCALE = 8.0


class _BitwiseVerificationError(RuntimeError):
    """Raised when captured replay graphs do not match scalar decoding bitwise."""


def resolve_replay_backend(value=None):
    value = value if value is not None else os.environ.get("ONYX_REPLAY_BACKEND", "auto")
    if value not in ("auto", "scalar", "graph", "off"):
        raise ValueError("ONYX_REPLAY_BACKEND must be auto, scalar, graph, or off")
    return value


def _model_family(model):
    if type(model) is qwen3.Qwen3ForCausalLM:
        return "qwen3"
    if type(model) is qwen2.Qwen2ForCausalLM:
        return "qwen2"
    return None


def _unsupported_reason(model):
    family = _model_family(model)
    if family is None:
        return "requires a Qwen2 or Qwen3 causal LM target"
    config = model.config
    if model.training or getattr(config, "_attn_implementation", None) != "sdpa":
        return "requires evaluation mode and full SDPA attention"
    if getattr(config, "rope_scaling", None) is not None:
        return "requires default rotary embeddings"
    if family == "qwen3":
        if getattr(model.model, "has_sliding_layers", False):
            return "requires full attention without sliding-window layers"
    else:
        if (getattr(config, "use_sliding_window", False)
                or any(kind != "full_attention" for kind in getattr(config, "layer_types", None) or ())):
            return "requires full attention without sliding-window layers"
    parameters = list(model.parameters())
    if not parameters:
        return "requires one CUDA device with FP16 weights"
    device = parameters[0].device
    if device.type != "cuda" or any(p.device != device or p.dtype != torch.float16 for p in parameters):
        return "requires one CUDA device with FP16 weights"
    return None


def _auto_unsupported_reason(model):
    return _unsupported_reason(model)


def _tiled_linear(inputs, weight, output, bias=None):
    width, in_features = inputs.shape
    size = weight.shape[0]
    # Keep wide-input tiles (e.g. down_proj K=12288) inside L2 across the batch.
    tile = 128 if in_features > 4096 else 256
    for start in range(0, size, tile):
        end = min(start + tile, size)
        w = weight[start:end].T[None].expand(width, -1, -1)
        if bias is None:
            torch.bmm(inputs[:, None, :], w, out=output[:, None, start:end])
        else:
            b = bias[start:end][None, None, :].expand(width, 1, -1)
            torch.baddbmm(b, inputs[:, None, :], w, out=output[:, None, start:end])
    return output


def _loop_exact_linear(inputs, weight, bias, output):
    width = inputs.shape[0]
    w_t = weight.t()
    if bias is None:
        for i in range(width):
            torch.mm(inputs[i:i + 1], w_t, out=output[i:i + 1])
    else:
        for i in range(width):
            torch.addmm(bias, inputs[i:i + 1], w_t, out=output[i:i + 1])
    return output


def _probe_bmm_widths(model, device, widths=_STAGE_REPLAY_WIDTHS):
    """Return the subset of widths where tiled bmm/baddbmm matches scalar F.linear bitwise."""
    seen = set()
    candidates = []
    layers = getattr(getattr(model, "model", None), "layers", ())
    if layers:
        for module in layers[0].modules():
            if type(module) is torch.nn.Linear:
                key = (module.weight.shape, module.bias is not None)
                if key not in seen:
                    seen.add(key)
                    candidates.append(module)
    if type(getattr(model, "lm_head", None)) is torch.nn.Linear:
        key = (model.lm_head.weight.shape, model.lm_head.bias is not None)
        if key not in seen:
            seen.add(key)
            candidates.append(model.lm_head)
    if not candidates:
        return frozenset()

    exact_widths = set()
    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    with torch.inference_mode():
        for width in widths:
            width_ok = True
            for module in candidates:
                out_features, in_features = module.weight.shape
                for scale in (1.0, 3.5):
                    x = torch.randn(
                        (width, in_features), generator=generator, device=device, dtype=torch.float16
                    ) * scale
                    ref = torch.cat(
                        [module(x[i:i + 1].unsqueeze(0)) for i in range(width)], dim=1
                    ).squeeze(0)
                    out = torch.empty((width, out_features), device=device, dtype=torch.float16)
                    _tiled_linear(x, module.weight, out, module.bias)
                    if not torch.equal(out, ref):
                        width_ok = False
                        break
                if not width_ok:
                    break
            if width_ok:
                exact_widths.add(width)
    return frozenset(exact_widths)


def _probe_bmm_exact(model, device):
    """Return True iff tiled bmm/baddbmm matches scalar F.linear bitwise on core replay widths."""
    return set(_REPLAY_WIDTHS).issubset(_probe_bmm_widths(model, device, _REPLAY_WIDTHS))


def _norm_per_token(module, inputs):
    return torch.cat([module(inputs[:, i:i + 1].contiguous()) for i in range(inputs.shape[1])], dim=1)


def _hybrid_norm(module, inputs):
    """Bitwise-exact batched RMSNorm matching 1-token reduction trees per row.

    PyTorch CUDA mean(-1) can pick a different reduction tree for M>1 vs M=1,
    changing FP32 variance by 1 ULP. Running only mean(-1) per token while
    batching cast, square, rsqrt, and weight scaling keeps bitwise parity with
    1-token scalar decoding at a fraction of the kernel launches.
    """
    if not (hasattr(module, "variance_epsilon") and hasattr(module, "weight")):
        return _norm_per_token(module, inputs)
    input_dtype = inputs.dtype
    xf = inputs.to(torch.float32)
    sq = xf.pow(2)
    var = torch.cat(
        [sq[:, i:i + 1].mean(-1, keepdim=True) for i in range(inputs.shape[1])],
        dim=1,
    )
    return module.weight * (xf * torch.rsqrt(var + module.variance_epsilon)).to(input_dtype)


def _sdpa_probe_prefix_lengths(widths):
    """Return short, aligned, odd, and max-context prefix lengths for SDPA probing."""
    max_prefix = _MAX_GRAPH_CONTEXT - max(widths)
    candidates = (4, 17, 128, 511, 1024, 2047, 4096, max_prefix)
    return tuple(dict.fromkeys(length for length in candidates if 0 < length <= max_prefix))


def _probe_sdpa_math_bmm(model, device, widths, *, prefix_lengths=None):
    """Return True iff pre-upcast FP32 bmm MATH SDPA matches scalar SDPA bitwise.

    On builds where GQA SDPA runs on SDPBackend.MATH (e.g. Windows PyTorch 2.6),
    pre-upcasting/repeating KV once per layer and running per-token 3D FP32 bmm
    avoids width-times repeated KV upcasts/copies while staying bitwise identical.
    """
    layers = getattr(getattr(model, "model", None), "layers", ())
    if not layers or not widths:
        return False
    prefix_lengths = _sdpa_probe_prefix_lengths(widths) if prefix_lengths is None else tuple(prefix_lengths)
    if not prefix_lengths:
        return False
    attn0 = layers[0].self_attn
    config = model.config
    hq = config.num_attention_heads
    hk = config.num_key_value_heads
    hd = getattr(attn0, "head_dim", config.hidden_size // hq)
    groups = hq // hk
    s_root = math.sqrt(attn0.scaling)
    generator = torch.Generator(device=device)
    generator.manual_seed(3)
    probe_widths = sorted({min(widths), max(widths)})
    with torch.inference_mode():
        for prefix_len in prefix_lengths:
            for width in probe_widths:
                total_len = prefix_len + width
                q = torch.randn((1, hq, width, hd), generator=generator, device=device, dtype=torch.float16)
                k = torch.randn((1, hk, total_len, hd), generator=generator, device=device, dtype=torch.float16)
                v = torch.randn((1, hk, total_len, hd), generator=generator, device=device, dtype=torch.float16)
                qf = (q.permute(2, 1, 0, 3).float() * s_root).contiguous().view(width, hq, 1, hd)
                kf_base = k.float() * s_root
                vf_base = v.float()
                if groups > 1:
                    kf_t = kf_base[0].unsqueeze(1).expand(hk, groups, total_len, hd).reshape(hq, total_len, hd).transpose(1, 2)
                    vf = vf_base[0].unsqueeze(1).expand(hk, groups, total_len, hd).reshape(hq, total_len, hd)
                else:
                    kf_t = kf_base[0].transpose(1, 2)
                    vf = vf_base[0]
                matched = True
                for i in (0, width // 2, width - 1):
                    end = total_len - width + i + 1
                    ref, _ = sdpa_attention_forward(
                        attn0,
                        q[:, :, i:i + 1].contiguous(),
                        k[:, :, :end].contiguous(),
                        v[:, :, :end].contiguous(),
                        None,
                        dropout=0.0,
                        scaling=attn0.scaling,
                        sliding_window=attn0.sliding_window,
                    )
                    w = torch.bmm(qf[i], kf_t[:, :, :end])
                    p = torch.softmax(w, dim=-1)
                    actual = torch.bmm(p, vf[:, :end]).transpose(0, 1).unsqueeze(0).half()
                    equal = torch.equal(actual, ref)
                    del ref, w, p, actual
                    if not equal:
                        matched = False
                        break
                del q, k, v, qf, kf_base, vf_base, kf_t, vf
                if not matched:
                    return False
    return True


def _probe_sdpa_zero_copy(model, device, widths, *, prefix_lengths=None):
    """Return True iff non-contiguous KV prefix slices match contiguous SDPA bitwise."""
    layers = getattr(getattr(model, "model", None), "layers", ())
    if not layers or not widths:
        return False
    prefix_lengths = _sdpa_probe_prefix_lengths(widths) if prefix_lengths is None else tuple(prefix_lengths)
    if not prefix_lengths:
        return False
    attn0 = layers[0].self_attn
    config = model.config
    hq = config.num_attention_heads
    hk = config.num_key_value_heads
    hd = getattr(attn0, "head_dim", config.hidden_size // hq)
    repeat_kv_fn = qwen3.repeat_kv if _model_family(model) == "qwen3" else qwen2.repeat_kv
    generator = torch.Generator(device=device)
    generator.manual_seed(2)
    probe_widths = sorted({min(widths), max(widths)})
    with torch.inference_mode():
        for prefix_len in prefix_lengths:
            for width in probe_widths:
                total_len = prefix_len + width
                q = torch.randn((1, hq, width, hd), generator=generator, device=device, dtype=torch.float16)
                k = torch.randn((1, hk, total_len, hd), generator=generator, device=device, dtype=torch.float16)
                v = torch.randn((1, hk, total_len, hd), generator=generator, device=device, dtype=torch.float16)
                q_pre = q.permute(2, 0, 1, 3).unsqueeze(3).contiguous()
                if use_gqa_in_sdpa(None, k):
                    rk, rv, sdpa_kwargs = k, v, {"enable_gqa": True}
                else:
                    rk = repeat_kv_fn(k, attn0.num_key_value_groups)
                    rv = repeat_kv_fn(v, attn0.num_key_value_groups)
                    sdpa_kwargs = {}
                matched = True
                for i in (0, width // 2, width - 1):
                    end = total_len - width + i + 1
                    ref, _ = sdpa_attention_forward(
                        attn0,
                        q[:, :, i:i + 1].contiguous(),
                        k[:, :, :end].contiguous(),
                        v[:, :, :end].contiguous(),
                        None,
                        dropout=0.0,
                        scaling=attn0.scaling,
                        sliding_window=attn0.sliding_window,
                    )
                    actual = F.scaled_dot_product_attention(
                        q_pre[i],
                        rk[:, :, :end],
                        rv[:, :, :end],
                        scale=attn0.scaling,
                        **sdpa_kwargs,
                    ).transpose(1, 2)
                    equal = torch.equal(actual, ref)
                    del ref, actual
                    if not equal:
                        matched = False
                        break
                del q, k, v, q_pre, rk, rv
                if not matched:
                    return False
    return True


class GraphReplayBackend:
    supports_expected_tokens = True

    def __init__(self, model, *, verify=True):
        self._model = weakref.ref(model)
        self._family = _model_family(model)
        self.device = next(model.parameters()).device
        self._lock = threading.RLock()
        self._stage_bundles = {}
        self._event = None
        self.closed = False
        self.widths = ()
        self._bmm_widths = frozenset()
        started = time.perf_counter()
        try:
            with graph_capture_setup(), torch.cuda.device(self.device), torch.inference_mode():
                bmm_widths = _probe_bmm_widths(model, self.device, _STAGE_REPLAY_WIDTHS)
                if set(_REPLAY_WIDTHS).issubset(bmm_widths):
                    self.strategy = "bmm"
                    self.widths = tuple(w for w in _STAGE_REPLAY_WIDTHS if w in bmm_widths)
                    self._bmm_widths = frozenset(self.widths)
                else:
                    self.strategy = "stage"
                    self.widths = _STAGE_REPLAY_WIDTHS
                    self._bmm_widths = frozenset()
                if _probe_sdpa_math_bmm(model, self.device, self.widths):
                    self._sdpa_mode = "fp32_bmm"
                elif _probe_sdpa_zero_copy(model, self.device, self.widths):
                    self._sdpa_mode = "zero_copy"
                else:
                    self._sdpa_mode = "contiguous"
                self._build_all_stage(model)
                torch.cuda.synchronize(self.device)
            if verify:
                self._verify_bitwise(model)
        except BaseException:
            self.close()
            raise
        self.setup_seconds = time.perf_counter() - started

    def _build_all_stage(self, model):
        for width in self.widths:
            self._stage_bundles[width] = self._build_stage_width(model, width)

    def _build_stage_width(self, model, width):
        config = model.config
        layers = model.model.layers
        attn0 = layers[0].self_attn
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        head_dim = getattr(attn0, "head_dim", hidden_size // num_heads)
        inter = config.intermediate_size
        is_qwen3 = self._family == "qwen3"
        rotary_fn = qwen3.apply_rotary_pos_emb if is_qwen3 else qwen2.apply_rotary_pos_emb
        use_bmm = width in getattr(self, "_bmm_widths", frozenset())
        use_fp32_bmm_sdpa = getattr(self, "_sdpa_mode", "contiguous") == "fp32_bmm"

        def exact_linear(x, weight, bias, out):
            if use_bmm:
                _tiled_linear(x, weight, out, bias)
            else:
                _loop_exact_linear(x, weight, bias, out)

        # Shared static buffers across all layers for this width (serialized by self._lock).
        h_in = torch.zeros((1, width, hidden_size), device=self.device, dtype=torch.float16)
        cos_in = torch.zeros((1, width, head_dim), device=self.device, dtype=torch.float16)
        sin_in = torch.zeros((1, width, head_dim), device=self.device, dtype=torch.float16)
        att_in = torch.zeros((1, width, num_heads * head_dim), device=self.device, dtype=torch.float16)
        # Store Q pre-formatted for the active SDPA path inside g_qkv.
        if use_fp32_bmm_sdpa:
            q_out = torch.empty((width, num_heads, 1, head_dim), device=self.device, dtype=torch.float32)
        else:
            q_out = torch.empty((width, 1, num_heads, 1, head_dim), device=self.device, dtype=torch.float16)
        k_out = torch.empty((1, kv_heads, width, head_dim), device=self.device, dtype=torch.float16)
        v_out = torch.empty((1, kv_heads, width, head_dim), device=self.device, dtype=torch.float16)
        normed_final = torch.empty((width, hidden_size), device=self.device, dtype=torch.float16)
        logits_out = torch.empty((width, config.vocab_size), device=self.device, dtype=torch.float16)

        q_buf = torch.empty((width, num_heads * head_dim), device=self.device, dtype=torch.float16)
        k_buf = torch.empty((width, kv_heads * head_dim), device=self.device, dtype=torch.float16)
        v_buf = torch.empty((width, kv_heads * head_dim), device=self.device, dtype=torch.float16)
        o_buf = torch.empty((width, hidden_size), device=self.device, dtype=torch.float16)
        gate_buf = torch.empty((width, inter), device=self.device, dtype=torch.float16)
        up_buf = torch.empty((width, inter), device=self.device, dtype=torch.float16)
        down_buf = torch.empty((width, hidden_size), device=self.device, dtype=torch.float16)

        def run_qkv(layer):
            normed = _hybrid_norm(layer.input_layernorm, h_in).reshape(width, hidden_size)
            attn = layer.self_attn
            exact_linear(normed, attn.q_proj.weight, attn.q_proj.bias, q_buf)
            exact_linear(normed, attn.k_proj.weight, attn.k_proj.bias, k_buf)
            exact_linear(normed, attn.v_proj.weight, attn.v_proj.bias, v_buf)
            q = q_buf.view(1, width, num_heads, head_dim)
            k = k_buf.view(1, width, kv_heads, head_dim)
            if is_qwen3:
                q = _hybrid_norm(attn.q_norm, q)
                k = _hybrid_norm(attn.k_norm, k)
            q, k = rotary_fn(q.transpose(1, 2), k.transpose(1, 2), cos_in, sin_in)
            if use_fp32_bmm_sdpa:
                q_out.copy_(q.permute(2, 1, 0, 3).float() * math.sqrt(attn.scaling))
            else:
                q_out.copy_(q.permute(2, 0, 1, 3).unsqueeze(3))
            k_out.copy_(k)
            v_out.copy_(v_buf.view(1, width, kv_heads, head_dim).transpose(1, 2))

        def run_omlp(layer):
            attn = layer.self_attn
            mlp = layer.mlp
            exact_linear(att_in.reshape(width, -1), attn.o_proj.weight, attn.o_proj.bias, o_buf)
            h = h_in + o_buf.unsqueeze(0)
            normed = _hybrid_norm(layer.post_attention_layernorm, h).reshape(width, hidden_size)
            exact_linear(normed, mlp.gate_proj.weight, mlp.gate_proj.bias, gate_buf)
            exact_linear(normed, mlp.up_proj.weight, mlp.up_proj.bias, up_buf)
            act = mlp.act_fn(gate_buf) * up_buf
            exact_linear(act, mlp.down_proj.weight, mlp.down_proj.bias, down_buf)
            # h_in is no longer read after `h = h_in + o_buf`; write directly into h_in.
            torch.add(h, down_buf.unsqueeze(0), out=h_in)

        def run_head_batched():
            normed_final.copy_(_hybrid_norm(model.model.norm, h_in).reshape(width, hidden_size))
            if model.lm_head.bias is None:
                torch.mm(normed_final, model.lm_head.weight.t(), out=logits_out)
            else:
                torch.addmm(model.lm_head.bias, normed_final, model.lm_head.weight.t(), out=logits_out)

        stream = _warmup_streams.get(self.device)
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            _warmup_streams[self.device] = stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                run_qkv(layers[0])
                run_omlp(layers[0])
                run_head_batched()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        pool = None
        layer_graphs = []
        for layer in layers:
            g_qkv = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_qkv, pool=pool):
                run_qkv(layer)
            pool = g_qkv.pool()
            g_omlp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_omlp, pool=pool):
                run_omlp(layer)
            layer_graphs.append((g_qkv, g_omlp))
        g_head = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_head, pool=pool):
            run_head_batched()

        return {
            "h_in": h_in, "cos_in": cos_in, "sin_in": sin_in, "att_in": att_in,
            "q_out": q_out, "k_out": k_out, "v_out": v_out,
            "normed_final": normed_final, "logits_out": logits_out,
            "scratch": (q_buf, k_buf, v_buf, o_buf, gate_buf, up_buf, down_buf),
            "layer_graphs": layer_graphs, "g_head": g_head, "use_bmm": use_bmm,
        }

    def _verify_bitwise(self, model):
        """Confirm captured replay matches scalar 1-token decoding bitwise on logits and KV."""
        vocab = max(int(getattr(model.config, "vocab_size", 4)), 1)
        prompt = [i % vocab for i in range(1, 5)]
        max_width = max(self.widths)
        with torch.cuda.device(self.device), torch.inference_mode():
            initial = prefill(model, prompt)
            seed = CacheState.from_prefill(initial.past_key_values, self.device)
            scalar = snapshot_cache(seed)
            token = initial.token_id.item()
            inputs, rows = [], []
            references = {}
            for step in range(max_width):
                inputs.append(token)
                row = scalar.extend(model, torch.tensor([[token]], device=self.device))
                rows.append(row)
                token = row[:, -1].argmax(-1).item()
                if step + 1 in self.widths:
                    references[step + 1] = (snapshot_cache(scalar), torch.cat(rows, dim=1))
            ok = True
            for width in self.widths:
                expected_cache, expected_logits = references[width]
                trial = snapshot_cache(seed)
                actual_logits = self.extend(trial, torch.tensor([inputs[:width]], device=self.device))
                width_ok = (
                    actual_logits is not None
                    and torch.equal(actual_logits, expected_logits)
                    and torch.equal(trial.attention_mask, expected_cache.attention_mask)
                    and torch.equal(trial.cache_position, expected_cache.cache_position)
                    and all(
                        torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                        for a, b in zip(trial.past_key_values.layers, expected_cache.past_key_values.layers)
                    )
                )
                del trial, actual_logits, expected_cache, expected_logits
                if not width_ok:
                    ok = False
                    break
            del initial, seed, scalar, row, rows, references
            if not ok:
                raise _BitwiseVerificationError(
                    "graph replay did not match scalar decoding bitwise on this GPU"
                )

    def _supports_checked(self, cache, ids, *, mask_verified: bool = False):
        model = self._model()
        widths = getattr(self, "widths", _REPLAY_WIDTHS)
        if not (
            not self.closed and model is not None and not model.training
            and type(cache) is CacheState and type(cache.past_key_values) is DynamicCache
            and not cache.past_key_values.offloading
            and all(type(layer) is DynamicLayer for layer in cache.past_key_values.layers)
            and ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] in widths
            and ids.device == self.device and ids.dtype == torch.long
            and cache.length + ids.shape[1] <= _MAX_GRAPH_CONTEXT
            and cache.attention_mask.shape == (1, cache.length)
        ):
            return False
        return (
            mask_verified
            or cache.has_unmodified_all_ones_mask()
            or bool(torch.all(cache.attention_mask == 1).item())
        )

    def supports(self, cache, ids):
        return self._supports_checked(cache, ids, mask_verified=False)

    def extend(self, cache, ids, *, expected_tokens=None, exact_last=False, expected_choices=None):
        """Return None for scalar fallback, without changing an unsupported cache."""
        with self._lock, torch.cuda.device(self.device), torch.inference_mode():
            if not self.supports(cache, ids):
                return None
            if self._event is not None:
                torch.cuda.current_stream(self.device).wait_event(self._event)
            trial = snapshot_cache(cache)
            exhausted = False
            self._active_expected_tokens = expected_tokens
            self._active_exact_last = exact_last
            self._active_expected_choices = expected_choices
            self._active_verify_only = False
            try:
                result = trial.extend(self, ids)
            except torch.OutOfMemoryError:
                exhausted = True
                result = None
            finally:
                self._active_expected_tokens = None
                self._active_exact_last = False
                self._active_expected_choices = None
                self._active_verify_only = False
                self._event = torch.cuda.Event()
                self._event.record(torch.cuda.current_stream(self.device))
            if exhausted:
                # Never publish a partially extended KV cache. Only this
                # recovery continues with scalar steps; later requests keep
                # the graphs, which the context limit normally keeps in budget.
                del trial
                torch.cuda.empty_cache()
                return None
            cache.past_key_values = trial.past_key_values
            cache.attention_mask = trial.attention_mask
            cache.cache_position = trial.cache_position
            cache._sync_all_ones_mask_from(trial)
            return result

    def extend_verified(
        self,
        cache,
        ids,
        *,
        expected_tokens,
        exact_last=False,
        expected_choices=None,
        mask_verified=False,
    ):
        """Verify a history chunk in place and commit only if every position matches.

        Returns `(True, last_logits)` on match or `(False, None)` on mismatch,
        OOM, or unsupported inputs without mutating `cache`.
        """
        with self._lock, torch.cuda.device(self.device), torch.inference_mode():
            if not self._supports_checked(cache, ids, mask_verified=mask_verified):
                return False, None
            if self._event is not None:
                torch.cuda.current_stream(self.device).wait_event(self._event)
            trial = snapshot_cache(cache)
            exhausted = False
            self._active_expected_tokens = expected_tokens
            self._active_exact_last = exact_last
            self._active_expected_choices = expected_choices
            self._active_verify_only = True
            self._active_verified = False
            try:
                last_logits = trial.extend(self, ids)
                matched = bool(self._active_verified)
            except torch.OutOfMemoryError:
                exhausted = True
                matched = False
                last_logits = None
            finally:
                self._active_expected_tokens = None
                self._active_exact_last = False
                self._active_expected_choices = None
                self._active_verify_only = False
                self._active_verified = False
                self._event = torch.cuda.Event()
                self._event.record(torch.cuda.current_stream(self.device))
            if exhausted:
                del trial
                torch.cuda.empty_cache()
                return False, None
            if not matched:
                del trial
                return False, None
            cache.past_key_values = trial.past_key_values
            cache.attention_mask = trial.attention_mask
            cache.cache_position = trial.cache_position
            cache._sync_all_ones_mask_from(trial)
            return True, last_logits

    def _call_stage(self, *, input_ids, past_key_values, cache_position):
        model = self._model()
        width = input_ids.shape[1]
        bundle = self._stage_bundles[width]
        repeat_kv_fn = qwen3.repeat_kv if self._family == "qwen3" else qwen2.repeat_kv

        hidden = model.model.embed_tokens(input_ids)
        cos, sin = model.model.rotary_emb(hidden, cache_position.unsqueeze(0))
        bundle["h_in"].copy_(hidden)
        bundle["cos_in"].copy_(cos)
        bundle["sin_in"].copy_(sin)

        q_out, k_out, v_out = bundle["q_out"], bundle["k_out"], bundle["v_out"]
        att_in, h_in = bundle["att_in"], bundle["h_in"]
        sdpa_mode = getattr(self, "_sdpa_mode", "contiguous")
        for layer, (g_qkv, g_omlp) in zip(model.model.layers, bundle["layer_graphs"]):
            attention = layer.self_attn
            g_qkv.replay()
            layer_idx = attention.layer_idx
            # DynamicLayer.update concatenates onto existing keys/values (allocating
            # fresh storage), so static k_out/v_out only need cloning before init.
            layer_cache = (
                past_key_values.layers[layer_idx]
                if layer_idx < len(past_key_values.layers)
                else None
            )
            if layer_cache is not None and layer_cache.is_initialized:
                key, value = past_key_values.update(
                    k_out, v_out, layer_idx,
                    {"sin": sin, "cos": cos, "cache_position": cache_position},
                )
            else:
                key, value = past_key_values.update(
                    k_out.clone(), v_out.clone(), layer_idx,
                    {"sin": sin, "cos": cos, "cache_position": cache_position},
                )
            total_len = key.shape[2]
            if sdpa_mode == "fp32_bmm":
                groups = attention.num_key_value_groups
                kf_base = key.float() * math.sqrt(attention.scaling)
                vf_base = value.float()
                if groups > 1:
                    hk_count = key.shape[1]
                    kf_t = (
                        kf_base[0].unsqueeze(1).expand(hk_count, groups, total_len, -1)
                        .reshape(hk_count * groups, total_len, -1)
                        .transpose(1, 2)
                    )
                    vf = (
                        vf_base[0].unsqueeze(1).expand(hk_count, groups, total_len, -1)
                        .reshape(hk_count * groups, total_len, -1)
                    )
                else:
                    kf_t = kf_base[0].transpose(1, 2)
                    vf = vf_base[0]
                rows = []
                for i in range(width):
                    end = total_len - width + i + 1
                    w = torch.bmm(q_out[i], kf_t[:, :, :end])
                    p = torch.softmax(w, dim=-1)
                    rows.append(torch.bmm(p, vf[:, :end]))
                att_in.copy_(torch.cat(rows, 1).transpose(0, 1).half().reshape(1, width, -1))
            else:
                if use_gqa_in_sdpa(None, key):
                    rk, rv, sdpa_kwargs = key, value, {"enable_gqa": True}
                else:
                    rk = repeat_kv_fn(key, attention.num_key_value_groups)
                    rv = repeat_kv_fn(value, attention.num_key_value_groups)
                    sdpa_kwargs = {}
                rows = []
                if sdpa_mode == "zero_copy":
                    for i in range(width):
                        end = total_len - width + i + 1
                        row = F.scaled_dot_product_attention(
                            q_out[i],
                            rk[:, :, :end],
                            rv[:, :, :end],
                            scale=attention.scaling,
                            **sdpa_kwargs,
                        ).transpose(1, 2)
                        rows.append(row)
                else:
                    for i in range(width):
                        end = total_len - width + i + 1
                        row = F.scaled_dot_product_attention(
                            q_out[i],
                            rk[:, :, :end].contiguous(),
                            rv[:, :, :end].contiguous(),
                            scale=attention.scaling,
                            **sdpa_kwargs,
                        ).transpose(1, 2)
                        rows.append(row)
                att_in.copy_(torch.cat(rows, 1).reshape(1, width, -1))
            g_omlp.replay()

        expected = getattr(self, "_active_expected_tokens", None)
        exact_last = getattr(self, "_active_exact_last", False)
        expected_choices = getattr(self, "_active_expected_choices", None)
        verify_only = getattr(self, "_active_verify_only", False)
        normed_final = bundle["normed_final"]
        if expected is None:
            # Direct callers expect bitwise-exact logits for every position.
            normed_final.copy_(_hybrid_norm(model.model.norm, h_in).reshape(width, -1))
            logits = torch.empty((width, model.config.vocab_size), device=self.device, dtype=torch.float16)
            if bundle.get("use_bmm", False):
                _tiled_linear(normed_final, model.lm_head.weight, logits, model.lm_head.bias)
            else:
                _loop_exact_linear(normed_final, model.lm_head.weight, model.lm_head.bias, logits)
            return SimpleNamespace(logits=logits.unsqueeze(0), past_key_values=past_key_values)

        # History replay: lm_head does not affect KV state. Run fast batched lm_head
        # first, then recompute exact M=1 lm_head only for ambiguous, mismatched, or
        # final-when-requested positions.
        bundle["g_head"].replay()
        logits = bundle["logits_out"]
        vocab_width = logits.shape[-1]
        masks = None
        if (
            expected_choices is not None
            and len(expected_choices) == width
            and all(isinstance(c, TokenMask) and c.blocked.shape[-1] == vocab_width for c in expected_choices)
        ):
            masks = expected_choices

        if masks is not None:
            blocked = torch.stack([m.blocked for m in masks])
            scores = logits.masked_fill(blocked, -torch.inf)
            if vocab_width >= 2 and any(len(m) >= 2 for m in masks):
                top2 = scores.topk(2, dim=-1)
                vals = top2.values.float()
                safe_margin = (
                    _LM_HEAD_SAFE_MARGIN_SCALE
                    * torch.finfo(logits.dtype).eps
                    * vals.abs().amax(-1).clamp_min(1)
                )
                needs_exact_t = (vals[:, 0] - vals[:, 1]) <= safe_margin
                argmax, needs_exact_raw = torch.stack(
                    (top2.indices[:, 0], needs_exact_t.to(torch.long))
                ).tolist()
                needs_exact = [bool(needs_exact_raw[i]) and len(masks[i]) >= 2 for i in range(width)]
            else:
                argmax = scores.argmax(dim=-1).tolist()
                needs_exact = [False] * width
        elif expected_choices is not None:
            # Non-TokenMask constrained fallback: compute exact M=1 logits for every row.
            argmax = list(expected)
            needs_exact = [True] * width
        else:
            if vocab_width >= 2:
                top2 = logits.topk(2, dim=-1)
                vals = top2.values.float()
                safe_margin = (
                    _LM_HEAD_SAFE_MARGIN_SCALE
                    * torch.finfo(logits.dtype).eps
                    * vals.abs().amax(-1).clamp_min(1)
                )
                needs_exact_t = (vals[:, 0] - vals[:, 1]) <= safe_margin
                argmax, needs_exact_raw = torch.stack(
                    (top2.indices[:, 0], needs_exact_t.to(torch.long))
                ).tolist()
                needs_exact = [bool(x) for x in needs_exact_raw]
            else:
                argmax = logits.argmax(dim=-1).tolist()
                needs_exact = [False] * width

        if exact_last:
            needs_exact[-1] = True
        recompute = [i for i in range(width) if needs_exact[i] or argmax[i] != expected[i]]
        if recompute:
            w_t = model.lm_head.weight.t()
            bias = model.lm_head.bias
            for i in recompute:
                if bias is None:
                    torch.mm(normed_final[i:i + 1], w_t, out=logits[i:i + 1])
                else:
                    torch.addmm(bias, normed_final[i:i + 1], w_t, out=logits[i:i + 1])

        if verify_only:
            if not recompute:
                matched = True
            elif masks is not None:
                recompute_rows = logits[recompute].masked_fill(
                    torch.stack([masks[i].blocked for i in recompute]), -torch.inf
                )
                recomputed = recompute_rows.argmax(dim=-1).tolist()
                matched = all(recomputed[k] == expected[i] for k, i in enumerate(recompute))
            elif expected_choices is not None:
                from onyx_cuda.masking import grammar_argmax

                matched = all(
                    grammar_argmax(logits[i:i + 1], expected_choices[i]).item() == expected[i]
                    for i in recompute
                )
            else:
                recomputed = logits[recompute].argmax(dim=-1).tolist()
                matched = all(recomputed[k] == expected[i] for k, i in enumerate(recompute))
            self._active_verified = matched
            last_logits = logits[-1:].clone() if matched else None
            return SimpleNamespace(logits=last_logits, past_key_values=past_key_values)

        return SimpleNamespace(logits=logits.clone().unsqueeze(0), past_key_values=past_key_values)

    def __call__(self, *, input_ids, past_key_values, cache_position, **kwargs):
        return self._call_stage(
            input_ids=input_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )

    def close(self):
        with self._lock:
            if self.closed:
                return
            self.closed = True
            if self._event is not None:
                self._event.synchronize()
            self._stage_bundles.clear()
            self._event = None


def close_replay_backend(model):
    with _lifecycle_lock:
        backend = getattr(model, "_onyx_replay_backend", None)
        if backend is not None:
            backend.close()
            delattr(model, "_onyx_replay_backend")
        if hasattr(model, "_onyx_replay_disabled"):
            delattr(model, "_onyx_replay_disabled")


def replay_backend_status(model, configuration):
    backend = getattr(model, "_onyx_replay_backend", None)
    if configuration["active"] == "graph" and (backend is None or backend.closed):
        return {**configuration, "active": "scalar",
                "reason": "graph backend was closed"}
    if configuration["active"] == "off" and model is not None and not getattr(model, "_onyx_replay_disabled", False):
        return {**configuration, "active": "scalar",
                "reason": "recovery disable flag was cleared"}
    return dict(configuration)


def prepare_replay_backend(model, mode="graph"):
    """Explicit setup once per loaded model; unsupported targets remain scalar.

    Weights and model configuration must remain immutable until this backend is
    closed. Setup failures propagate after releasing partially built graphs.
    """
    with _lifecycle_lock:
        return _prepare(model, resolve_replay_backend(mode))


def _prepare(model, mode):
    existing = getattr(model, "_onyx_replay_backend", None)
    if mode == "off":
        close_replay_backend(model)
        if model is not None:
            model._onyx_replay_disabled = True
        return {"requested": mode, "active": "off", "setup_seconds": 0.0}
    if hasattr(model, "_onyx_replay_disabled"):
        delattr(model, "_onyx_replay_disabled")
    if mode == "scalar":
        close_replay_backend(model)
        return {"requested": mode, "active": "scalar", "setup_seconds": 0.0}
    reason = _auto_unsupported_reason(model) if mode == "auto" else _unsupported_reason(model)
    if reason:
        close_replay_backend(model)
        return {"requested": mode, "active": "scalar", "reason": reason, "setup_seconds": 0.0}
    if existing is None or existing.closed:
        try:
            existing = GraphReplayBackend(model)
        except torch.OutOfMemoryError:
            # An explicit graph request fails startup; the default keeps serving.
            if mode != "auto":
                raise
            close_replay_backend(model)
            torch.cuda.empty_cache()
            return {"requested": mode, "active": "scalar", "setup_seconds": 0.0,
                    "reason": "CUDA memory exhausted while preparing graph recovery"}
        except _BitwiseVerificationError as error:
            if mode != "auto":
                raise RuntimeError(str(error)) from error
            close_replay_backend(model)
            torch.cuda.empty_cache()
            return {"requested": mode, "active": "scalar", "setup_seconds": 0.0,
                    "reason": str(error)}
        model._onyx_replay_backend = existing
    return {
        "requested": mode,
        "active": "graph",
        "strategy": getattr(existing, "strategy", "bmm"),
        "setup_seconds": existing.setup_seconds,
    }
