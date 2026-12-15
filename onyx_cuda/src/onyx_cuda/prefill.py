"""Cached model prefill with bounded attention workspace."""

from typing import NamedTuple
import inspect

import torch
from transformers import PreTrainedModel
from transformers.cache_utils import Cache


class PrefillResult(NamedTuple):
    logits: torch.Tensor | None
    past_key_values: Cache
    token_id: torch.Tensor | None


def _base_model_for_kv(model: PreTrainedModel):
    """Return the base transformer when safe to skip lm_head on KV-only chunks."""
    if type(model).__name__ not in ("Qwen2ForCausalLM", "Qwen3ForCausalLM"):
        return None
    if "forward" in getattr(model, "__dict__", ()):
        return None
    base = getattr(model, "model", None)
    if base is not None and callable(base) and hasattr(model, "lm_head"):
        return base
    return None


def prefill(
    model: PreTrainedModel,
    prompt_token_ids: list[int],
    *,
    chunk_size: int = 1024,
    compute_logits: bool = True,
) -> PrefillResult:
    """Prefill the complete prompt in cached chunks and optionally select the next token."""
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Onyx CUDA prefill requires a model on CUDA")

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("prefill chunk_size must be a positive integer")
    if not prompt_token_ids:
        raise ValueError("prefill requires a nonempty prompt")
    input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=device)
    total_len = input_ids.shape[1]
    base_model = _base_model_for_kv(model)
    with torch.inference_mode():
        # Avoid retaining prompt_length x vocabulary logits for long contexts.
        # Preserve support for causal LMs without the optional Transformers API.
        options = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
        cache = None
        output = None
        # Bound attention workspace on GPUs whose SDPA path materializes scores.
        # Causal cached chunks preserve the full context; no prompt truncation.
        for offset in range(0, total_len, chunk_size):
            end = min(offset + chunk_size, total_len)
            chunk = input_ids[:, offset:end]
            need_chunk_logits = compute_logits and end == total_len
            if not need_chunk_logits and base_model is not None:
                output = base_model(input_ids=chunk, use_cache=True, past_key_values=cache)
            else:
                output = model(input_ids=chunk, use_cache=True, past_key_values=cache, **options)
            cache = output.past_key_values

    if not compute_logits:
        return PrefillResult(None, cache, None)
    logits = output.logits[:, -1, :].clone()
    token_id = logits.argmax(dim=-1)
    return PrefillResult(logits, cache, token_id)
