"""Runtime settings shared by the API, generators, and validation tools."""

import os
import re
from dataclasses import dataclass

from onyx_cuda.revisions import MODEL_REVISIONS

DEFAULT_DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_TARGET_MODEL = "Qwen/Qwen3-8B"
# Once draft graphs halved draft cost, gamma 3 beat gamma 2: 1.462x vs 1.397x
# (2080 Ti, September 28, graph recovery), with no workload category slower.
DEFAULT_GAMMA = 3
DEFAULT_CONTEXT_TOKENS = 8192
DEFAULT_OUTPUT_TOKENS = 4096


@dataclass(frozen=True)
class ServiceLimits:
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    output_tokens: int = DEFAULT_OUTPUT_TOKENS
    active_requests: int = 8
    stream_buffer_chunks: int = 64


def resolve_service_limits() -> ServiceLimits:
    values = {}
    for field, variable in (
        ("context_tokens", "ONYX_MAX_CONTEXT_TOKENS"),
        ("output_tokens", "ONYX_MAX_OUTPUT_TOKENS"),
        ("active_requests", "ONYX_MAX_ACTIVE_REQUESTS"),
        ("stream_buffer_chunks", "ONYX_STREAM_BUFFER_CHUNKS"),
    ):
        raw = os.environ.get(variable)
        if raw is not None:
            if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
                raise ValueError(f"{variable} must be a positive integer")
            values[field] = int(raw)
    limits = ServiceLimits(**values)
    if limits.output_tokens >= limits.context_tokens:
        raise ValueError("Output limit must leave room for a prompt within the context limit")
    return limits

MODEL_ENVIRONMENT_VARIABLES = (
    "ONYX_TARGET_MODEL", "ONYX_TARGET_REVISION", "ONYX_DRAFT_MODEL", "ONYX_DRAFT_REVISION",
)


def validate_model_id(value: str) -> str:
    """Accept repository IDs, never a local directory or arbitrary URL."""
    if (not isinstance(value, str) or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", value, re.ASCII)
            or any(part.startswith((".", "-")) or part.endswith((".", "-"))
                   or ".." in part or "--" in part or len(part) > 96 for part in value.split("/"))
            or os.path.isdir(value)):
        raise ValueError("Models must be Hugging Face repository IDs, not paths or URLs")
    return value


def _setting(explicit: str | None, name: str, default: str | None = None) -> str | None:
    value = explicit if explicit is not None else os.environ.get(name, default)
    if value is not None and (not isinstance(value, str) or not value.strip() or value != value.strip()):
        raise ValueError(f"{name} must be a nonempty string without surrounding whitespace")
    return value


@dataclass(frozen=True)
class ModelSelection:
    target_model: str
    target_revision: str | None
    draft_model: str
    draft_revision: str | None


def resolve_model_selection(*, target_model: str | None = None, target_revision: str | None = None,
                            draft_model: str | None = None, draft_revision: str | None = None) -> ModelSelection:
    target = validate_model_id(_setting(target_model, "ONYX_TARGET_MODEL", DEFAULT_TARGET_MODEL))
    draft = validate_model_id(_setting(draft_model, "ONYX_DRAFT_MODEL", DEFAULT_DRAFT_MODEL))
    return ModelSelection(
        target, _setting(target_revision, "ONYX_TARGET_REVISION", MODEL_REVISIONS.get(target)),
        draft, _setting(draft_revision, "ONYX_DRAFT_REVISION", MODEL_REVISIONS.get(draft)),
    )


def resolve_vram_guard(value: str | None = None) -> str:
    value = value if value is not None else os.environ.get("ONYX_VRAM_GUARD", "on")
    if value not in ("on", "off"):
        raise ValueError("ONYX_VRAM_GUARD must be on or off")
    return value


# Settings for removed features, with the value that matched current behavior.
REMOVED_SETTINGS = {"ONYX_GREEDY_BACKEND": "torch", "ONYX_SPECULATIVE_MODE": "fixed"}


def reject_removed_settings() -> None:
    """Fail at startup rather than silently ignore a request for a removed feature."""
    for name, default in REMOVED_SETTINGS.items():
        value = os.environ.get(name)
        if value is not None and value != default:
            raise ValueError(f"{name}={value} is no longer supported; unset {name}")
