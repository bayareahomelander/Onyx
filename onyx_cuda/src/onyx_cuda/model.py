"""CUDA model loading and draft/target compatibility."""

from collections.abc import Sequence
import gc
from typing import NamedTuple
import re

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from onyx_cuda.device import require_cuda
from onyx_cuda.config import (
    DEFAULT_DRAFT_MODEL, DEFAULT_TARGET_MODEL, ModelSelection, resolve_model_selection,
    resolve_vram_guard, validate_model_id,
)
from onyx_cuda.prompt import format_prompt
from onyx_cuda.revisions import MODEL_REVISIONS
from onyx_cuda.vocabulary import build_token_byte_vocabulary, get_token_byte_vocabulary

MODEL_ID = DEFAULT_DRAFT_MODEL
TARGET_MODEL_ID = DEFAULT_TARGET_MODEL


class LoadedModel(NamedTuple):
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    revision: str

    @property
    def model_id(self) -> str | None:
        return getattr(self.model, "_onyx_model_id", None) or getattr(
            getattr(self.model, "config", None), "_name_or_path", None
        )


class LoadedModelPair(NamedTuple):
    draft: LoadedModel | None
    target: LoadedModel


class ModelMetadata(NamedTuple):
    config: object
    tokenizer: PreTrainedTokenizerBase
    revision: str


def _inspect_config(model_id: str, *, revision: str | None = None) -> tuple[object, str]:
    """Resolve and validate config/revision without loading tokenizer, weights, or CUDA."""
    validate_model_id(model_id)
    if revision is not None and (not isinstance(revision, str) or not revision.strip() or revision != revision.strip()):
        raise ValueError("Model revision must be a nonempty string without surrounding whitespace")
    requested_revision = revision or MODEL_REVISIONS.get(model_id)
    config = AutoConfig.from_pretrained(model_id, revision=requested_revision, trust_remote_code=False)
    resolved = getattr(config, "_commit_hash", None)
    if not resolved:
        raise RuntimeError(f"Could not resolve a revision for {model_id}")
    if requested_revision and re.fullmatch(r"[a-fA-F0-9]{40}", requested_revision) and resolved != requested_revision:
        raise RuntimeError(f"Resolved revision for {model_id} differs from the validation pin")
    if not isinstance(resolved, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", resolved):
        raise RuntimeError(f"Could not resolve an immutable revision for {model_id}")

    if getattr(config, "quantization_config", None) is not None:
        raise ValueError("Prequantized models are unsupported; this loader uses FP16 weights")
    return config, resolved


def inspect_model(model_id: str, *, revision: str | None = None) -> ModelMetadata:
    """Resolve and validate configuration/tokenizer without loading weights or CUDA."""
    config, resolved = _inspect_config(model_id, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=resolved, trust_remote_code=False)
    _validate_tokenizer(tokenizer, config)
    return ModelMetadata(config, tokenizer, resolved)


def _cuda_vram_bytes(device: torch.device, *, required_bytes: int = 0) -> tuple[int, int]:
    """Return (free_bytes, total_bytes) for device, reclaiming unused PyTorch cache if needed."""
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if required_bytes >= free_bytes:
        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return free_bytes, total_bytes


def _check_vram_fit(
    device: torch.device,
    models: Sequence[tuple[str, object]],
    *,
    vram_guard: str | None = None,
) -> None:
    """Fail fast before weight loading when FP16 weights alone exceed free CUDA VRAM."""
    guard = resolve_vram_guard(vram_guard)
    if guard == "off":
        return
    from onyx_cuda.preflight import estimate_memory

    estimates = [
        (model_id, estimate_memory(config)["fp16_weight_bytes"])
        for model_id, config in models
    ]
    required_bytes = sum(weight_bytes for _, weight_bytes in estimates)
    free_bytes, total_bytes = _cuda_vram_bytes(device, required_bytes=required_bytes)
    if required_bytes >= free_bytes:
        gib = 1024 ** 3
        if len(estimates) == 1:
            model_id, weight_bytes = estimates[0]
            requirement = f"{model_id} requires {weight_bytes / gib:.2f} GiB"
        else:
            parts = " + ".join(
                f"{model_id} ({weight_bytes / gib:.2f} GiB)"
                for model_id, weight_bytes in estimates
            )
            requirement = f"{parts} require {required_bytes / gib:.2f} GiB"
        raise RuntimeError(
            f"Insufficient CUDA VRAM for FP16 model weights on {device}: {requirement}, "
            f"but only {free_bytes / gib:.2f} GiB free of {total_bytes / gib:.2f} GiB total VRAM is available "
            f"(plus KV cache and runtime overhead). Select smaller models with "
            f"ONYX_TARGET_MODEL / ONYX_DRAFT_MODEL (or set ONYX_SPECULATIVE_GAMMA=0 for target-only, "
            f"or ONYX_VRAM_GUARD=off to bypass this check)."
        )


def _preflight_pair_vram(
    selection: ModelSelection,
    *,
    include_draft: bool,
    vram_guard: str,
) -> None:
    """Check combined target (+ draft) FP16 weights against free VRAM before loading any model."""
    if vram_guard == "off":
        return
    device = require_cuda()
    models = [
        (selection.target_model, _inspect_config(selection.target_model, revision=selection.target_revision)[0])
    ]
    if include_draft:
        models.append(
            (selection.draft_model, _inspect_config(selection.draft_model, revision=selection.draft_revision)[0])
        )
    _check_vram_fit(device, models, vram_guard=vram_guard)


def load_model(
    model_id: str = MODEL_ID,
    *,
    revision: str | None = None,
    vram_guard: str | None = None,
) -> LoadedModel:
    """Load a pinned bundled model, or resolve an explicitly selected model/revision."""
    guard = resolve_vram_guard(vram_guard)
    device = require_cuda()
    config, tokenizer, revision = inspect_model(model_id, revision=revision)
    _check_vram_fit(device, [(model_id, config)], vram_guard=guard)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        config=config,
        dtype=torch.float16,
        trust_remote_code=False,
        # Materialize checkpoint tensors on CUDA as they are loaded, avoiding a
        # complete FP16 model in host RAM. The explicit map never CPU-offloads.
        device_map={"": device},
    )
    model.eval()
    model._onyx_model_id = model_id
    loaded = LoadedModel(model, tokenizer, revision)
    _validate_runtime(loaded)
    return loaded


def _validate_tokenizer(tokenizer, config) -> None:
    get_token_byte_vocabulary(tokenizer, config.vocab_size)
    prompt = format_prompt(tokenizer, [{"role": "user", "content": "Hi"}])
    if not prompt.token_ids or tokenizer.eos_token_id is None:
        raise ValueError("A nonempty chat template and EOS token are required")


def _validate_runtime(loaded: LoadedModel) -> None:
    """Smoke-test the actual forward/cache/rollback contract before serving."""
    from transformers.cache_utils import Cache
    from onyx_cuda.cache import CacheState

    try:
        device = next(loaded.model.parameters()).device
        prompt = format_prompt(loaded.tokenizer, [{"role": "user", "content": "Hi"}])
        ids = torch.tensor([prompt.token_ids[:3]], device=device, dtype=torch.long)
        with torch.inference_mode():
            output = loaded.model(input_ids=ids, use_cache=True)
            if not isinstance(output.past_key_values, Cache):
                raise ValueError("Transformers Cache output is required")
            cache = CacheState.from_prefill(output.past_key_values, device)
            start = ids.shape[1]
            if cache.length != start:
                raise ValueError("Prefill cache length is incorrect")
            token = output.logits[:, -1, :].argmax(-1)[:, None]
            expected = cache.extend(loaded.model, token).clone()
            if cache.length != start + 1:
                raise ValueError("Cache extension is unsupported")
            cache.crop(start)
            if cache.length != start:
                raise ValueError("Cache rollback is unsupported")
            replay = cache.extend(loaded.model, token)
            if (cache.length != start + 1 or replay.shape != (1, 1, loaded.model.config.vocab_size)
                    or not torch.isfinite(replay).all()
                    or not torch.allclose(expected, replay, rtol=1e-3, atol=1e-3)):
                raise ValueError("Cache replay changed logits or produced invalid output")
    except Exception as error:
        raise RuntimeError(f"Model {loaded.model_id} failed CUDA forward/cache validation: {error}") from error


def describe_model_pair(pair) -> dict:
    """Report observed identities, including explicitly injected engines."""
    def describe(loaded):
        if loaded is None:
            return None
        model = getattr(loaded, "model", None)
        config = getattr(model, "config", None)
        dtype = getattr(model, "dtype", None)
        model_id = getattr(loaded, "model_id", None) or getattr(config, "_name_or_path", None)
        revision = getattr(loaded, "revision", None)
        return {"id": model_id, "revision": revision, "precision": str(dtype) if dtype is not None else None,
                "validated_snapshot": model_id in MODEL_REVISIONS and revision == MODEL_REVISIONS[model_id]}
    return {"target": describe(getattr(pair, "target", None)), "draft": describe(getattr(pair, "draft", None))}


def _require_compatible_models(draft: LoadedModel, target: LoadedModel) -> None:
    require_compatible_metadata(
        ModelMetadata(draft.model.config, draft.tokenizer, draft.revision),
        ModelMetadata(target.model.config, target.tokenizer, target.revision),
    )


def require_compatible_metadata(draft: ModelMetadata, target: ModelMetadata) -> None:
    """Apply the same pair contract before or after loading weights."""
    draft_width = draft.config.vocab_size
    target_width = target.config.vocab_size
    if draft_width != target_width:
        raise RuntimeError(
            f"Draft and target logits vocabulary sizes differ: "
            f"{draft_width} != {target_width}"
        )

    draft_bytes = build_token_byte_vocabulary(
        draft.tokenizer, draft_width
    ).token_bytes
    target_bytes = build_token_byte_vocabulary(
        target.tokenizer, target_width
    ).token_bytes
    # Both models consume target-token IDs. A target may add tokens in unused
    # draft embedding slots; proposals for those IDs still require target
    # verification. Existing draft tokens must retain identical byte meanings.
    draft_ids = set(draft.tokenizer.get_vocab().values())
    for token_id, (draft_value, target_value) in enumerate(zip(draft_bytes, target_bytes)):
        if draft_value != target_value and token_id in draft_ids:
            raise RuntimeError(f"Draft and target token bytes differ at token ID {token_id}")
    if draft.tokenizer.eos_token_id != target.tokenizer.eos_token_id:
        raise RuntimeError("Draft and target EOS token IDs differ")
    target_special = set(target.tokenizer.all_special_ids)
    for token_id in draft.tokenizer.all_special_ids:
        if (token_id not in target_special or
                draft.tokenizer.convert_ids_to_tokens(token_id) !=
                target.tokenizer.convert_ids_to_tokens(token_id)):
            raise RuntimeError("Draft and target special token IDs differ")
    # Chat templates need not match: the target alone formats prompts, defines
    # grammar bytes, decodes output, and determines acceptance/termination.


def load_model_pair(
    *,
    include_draft: bool = True,
    selection: ModelSelection | None = None,
    vram_guard: str | None = None,
) -> LoadedModelPair:
    """Load the target and, when requested, a compatible draft on cuda:0."""
    guard = resolve_vram_guard(vram_guard)
    selection = selection if selection is not None else resolve_model_selection()
    _preflight_pair_vram(selection, include_draft=include_draft, vram_guard=guard)
    target = load_model(selection.target_model, revision=selection.target_revision, vram_guard=guard)
    if not include_draft:
        return LoadedModelPair(None, target)
    try:
        draft = load_model(selection.draft_model, revision=selection.draft_revision, vram_guard=guard)
        _require_compatible_models(draft, target)
    except BaseException:
        del target
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    # Publish one canonical tokenizer so all API and programmatic consumers use
    # target semantics, including thinking markers unknown to the draft tokenizer.
    draft = draft._replace(tokenizer=target.tokenizer)
    return LoadedModelPair(draft, target)
