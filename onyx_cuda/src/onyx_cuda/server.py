"""OpenAI-shaped request and response models plus the HTTP application factory."""

import asyncio
import gc
import hashlib
import json
import logging
import os
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from decimal import Decimal
from importlib.resources import files
from time import time
from typing import TYPE_CHECKING, Annotated, Any, Callable, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from onyx_cuda.config import (reject_removed_settings, resolve_model_selection,
                              DEFAULT_GAMMA, DEFAULT_CONTEXT_TOKENS, DEFAULT_OUTPUT_TOKENS,
                              resolve_service_limits, resolve_vram_guard)

if TYPE_CHECKING:
    from onyx_cuda._rust import CompiledGrammar

MODEL_ID = "onyx-speculative"
SERVICE_VERSION = "0.2.0"
GAMMA = DEFAULT_GAMMA
# Default service envelope validated on the 22 GiB server; configurable at startup.
MAX_OUTPUT_TOKENS = DEFAULT_OUTPUT_TOKENS
MAX_CONTEXT_TOKENS = DEFAULT_CONTEXT_TOKENS
MAX_CHOICES = 4


class RequestCapacityMiddleware:
    """Count requests through completion, including streaming and cancellation."""

    def __init__(self, app, *, capacity: int):
        self.app = app
        self.capacity = capacity
        self.active = 0

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope.get("method") != "POST"
                or scope.get("path", "").rstrip("/") != "/v1/chat/completions"):
            return await self.app(scope, receive, send)
        # No await between checking and incrementing: admission is atomic on
        # the application's event loop. Each process owns its own model/counter.
        if self.active >= self.capacity:
            response = JSONResponse(
                status_code=429, content={"detail": "Generation capacity reached; retry later"},
                headers={"Retry-After": "1"},
            )
            return await response(scope, receive, send)
        self.active += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.active -= 1


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: Literal["system", "user", "assistant"]
    content: str


class TextResponseFormat(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["text"]


class ResponseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, serialize_by_alias=True)
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    description: str | None = None
    schema_: dict[str, Any] = Field(alias="schema")
    strict: Literal[True] = True

    @field_validator("strict", mode="before")
    @classmethod
    def require_boolean(cls, value):
        if not isinstance(value, bool):
            raise ValueError("strict must be a boolean")
        return value


class SchemaResponseFormat(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["json_schema"]
    json_schema: ResponseSchema


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: str = MODEL_ID
    messages: list[ChatMessage] = Field(min_length=1, max_length=128)
    max_tokens: int = Field(
        default=1024, ge=1,
        validation_alias=AliasChoices("max_tokens", "max_completion_tokens")
    )
    temperature: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    stream: bool = False
    enable_thinking: bool = False
    # None follows the server's speculation setting; false runs the target alone,
    # so one server can compare both modes on the same prompt.
    speculative: bool | None = None
    regex: str | None = None
    json_schema: dict[str, Any] | None = None
    response_format: (
        Annotated[TextResponseFormat | SchemaResponseFormat, Field(discriminator="type")] | None
    ) = None
    compact_json: bool = True
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    seed: int | None = Field(default=None, ge=-(2**63), le=2**64 - 1)
    n: int = Field(default=1, ge=1, le=MAX_CHOICES)
    stop: list[str] | None = Field(default=None, max_length=4)

    @field_validator("stop", mode="before")
    @classmethod
    def normalize_stop(cls, value):
        return [value] if isinstance(value, str) else value

    @field_validator("stop")
    @classmethod
    def reject_empty_stops(cls, value):
        if value is not None and (not value or any(not item for item in value)):
            raise ValueError("stop must contain one to four nonempty strings")
        return value

    @property
    def effective_json_schema(self) -> dict[str, Any] | None:
        if isinstance(self.response_format, SchemaResponseFormat):
            return self.response_format.json_schema.schema_
        return self.json_schema

    @model_validator(mode="after")
    def validate_options(self):
        if sum(len(message.content) for message in self.messages) > 131072:
            raise ValueError("Message content exceeds 131072 characters")
        if self.stream and self.n != 1:
            raise ValueError("stream=true supports only n=1")
        if (
            sum(value is not None for value in (self.regex, self.json_schema, self.response_format))
            > 1
        ):
            raise ValueError("regex, json_schema, and response_format are mutually exclusive")
        if self.regex is not None and self.stop is not None:
            raise ValueError(
                "stop is unsupported with regex output; the regex determines completion"
            )
        if self.effective_json_schema is not None and self.stop is not None:
            raise ValueError(
                "stop is unsupported with JSON output; the schema determines completion"
            )
        if "compact_json" in self.model_fields_set and self.compact_json and self.stream:
            raise ValueError("compact_json=true is unsupported with streaming")
        if self.speculative and self.temperature > 0:
            raise ValueError("speculative=true requires temperature 0; sampling runs the target alone")
        return self


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Literal["stop", "length"] = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OnyxMetrics(BaseModel):
    tokens_per_second: float | None = None
    acceptance_rate: float | None = None
    ttft_ms: float | None = None
    grammar_constrained: bool | None = None
    speculative_iterations: int | None = None
    speculative: bool | None = None
    total_ms: float | None = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid4().hex[:12]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo
    onyx_metrics: OnyxMetrics | None = None


class ChatCompletionChunkDelta(BaseModel):
    role: str | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int
    delta: ChatCompletionChunkDelta
    finish_reason: Literal["stop", "length"] | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    # Sent only on the finishing chunk.
    usage: UsageInfo | None = None
    onyx_metrics: OnyxMetrics | None = None


def _load_configured_engine(gamma: int = GAMMA, selection=None, *, vram_guard: str | None = None) -> Any:
    from onyx_cuda.model import load_model_pair

    return load_model_pair(include_draft=gamma > 0, selection=selection, vram_guard=vram_guard)


def _release_cuda_memory() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not cuda.is_available():
        return
    cuda.empty_cache()


def get_engine(app: FastAPI, model: str = MODEL_ID) -> Any:
    engines = getattr(app.state, "engines", {})
    if model not in engines:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model}'. Available: {list(engines)}",
        )
    return engines[model]


def format_messages_as_prompt(messages: list[ChatMessage]) -> str:
    parts = []
    for message in messages:
        if message.role == "system":
            parts.append(f"System: {message.content}")
        elif message.role == "user":
            parts.append(f"User: {message.content}")
        elif message.role == "assistant":
            parts.append(f"Assistant: {message.content}")
    parts.append("Assistant:")
    return "\n".join(parts)


def _encode_text(tokenizer, text: str) -> list[int]:
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer.encode(text)
    return list(token_ids)


def format_request_messages(messages: list[ChatMessage], tokenizer, *, enable_thinking: bool = False) -> tuple[str, list[int]]:
    chat_messages = [{"role": message.role, "content": message.content} for message in messages]
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if apply_chat_template is not None:
        try:
            text = apply_chat_template(chat_messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=enable_thinking)
            token_ids = apply_chat_template(
                chat_messages, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
            )
            return text, list(token_ids)
        except TypeError:
            pass
    text = format_messages_as_prompt(messages)
    return text, _encode_text(tokenizer, text)


def resolve_stop_sequences(stop: list[str] | None, tokenizer) -> list[list[int]] | None:
    if not stop:
        return None
    sequences = []
    for sequence in stop:
        if not sequence:
            continue
        token_ids = _encode_text(tokenizer, sequence)
        if token_ids:
            sequences.append(token_ids)
    return sequences or None


def _request_prompt_token_ids(request: ChatCompletionRequest, engine, *, context_limit=MAX_CONTEXT_TOKENS,
                              fit_budget: bool = False) -> list[int]:
    _text, token_ids = format_request_messages(request.messages, engine.target.tokenizer,
                                               enable_thinking=request.enable_thinking)
    limit = context_limit
    for loaded in (engine.target, engine.draft):
        if loaded is not None:
            context = getattr(getattr(loaded.model, "config", None), "max_position_embeddings", None)
            if isinstance(context, int) and context > 0:
                limit = min(limit, context)
    if fit_budget and 0 < len(token_ids) < limit:
        # A budget the client omitted shrinks to the room the prompt leaves.
        request.max_tokens = min(request.max_tokens, limit - len(token_ids))
    if not token_ids or len(token_ids) + request.max_tokens > limit:
        raise HTTPException(
            status_code=422,
            detail=f"Prompt plus max_tokens must fit within {limit} tokens (prompt: {len(token_ids)})",
        )
    return token_ids


def prepare_generation(request: ChatCompletionRequest, engine, *, gamma: int = GAMMA,
                       prompt_token_ids: list[int] | None = None,
                       grammar: "CompiledGrammar | None" = None) -> dict[str, Any]:
    tokenizer = engine.target.tokenizer
    if prompt_token_ids is None:
        prompt_token_ids = _request_prompt_token_ids(request, engine)
    json_schema = (
        json.dumps(request.effective_json_schema)
        if request.effective_json_schema is not None
        else None
    )
    arguments = {
        "draft_model": engine.draft.model if engine.draft is not None else None,
        "target_model": engine.target.model,
        "prompt_token_ids": prompt_token_ids,
        "max_tokens": request.max_tokens,
        "gamma": gamma,
        "eos_token_ids": tokenizer.eos_token_id,
        "stop_sequences": resolve_stop_sequences(request.stop, tokenizer),
        "temperature": request.temperature,
        "top_p": request.top_p,
        "seed": request.seed,
        "regex": request.regex,
        "json_schema": json_schema,
    }
    if request.regex is not None or json_schema is not None:
        arguments["token_byte_vocabulary"] = _build_vocabulary(
            tokenizer, engine.target.model.config.vocab_size
        )
    if grammar is not None:
        # Compiled before the engine lock; generation installs it instead.
        arguments["grammar"] = grammar
    return arguments


def truncate_at_stop(text: str, stop: list[str] | None) -> str:
    positions = [text.find(sequence) for sequence in (stop or []) if sequence]
    positions = [position for position in positions if position >= 0]
    return text[: min(positions)] if positions else text


def _request_gamma(request: ChatCompletionRequest, server_gamma: int) -> int:
    return 0 if request.speculative is False else server_gamma


def _build_metrics(timings, request: ChatCompletionRequest, gamma: int) -> OnyxMetrics:
    grammar_constrained = request.regex is not None or request.effective_json_schema is not None
    # Positive temperature samples from the target alone whatever the gamma.
    speculative = gamma > 0 and request.temperature == 0
    if timings is None:
        return OnyxMetrics(grammar_constrained=grammar_constrained, speculative=speculative)
    return OnyxMetrics(
        tokens_per_second=timings.decode_tokens_per_second,
        acceptance_rate=timings.acceptance_rate,
        ttft_ms=timings.time_to_first_token_seconds * 1000,
        grammar_constrained=grammar_constrained,
        speculative_iterations=timings.speculative_iteration_count,
        speculative=speculative,
        total_ms=timings.total_seconds * 1000,
    )


def _validate_json_response(schema: dict[str, Any], output: str) -> str:
    from onyx_cuda import _rust

    # The request's schema compiled before generation. Skipping its checks
    # avoids rebuilding pattern DFAs, which matching the output does not use.
    return _rust.validate_json_output(json.dumps(schema), output, schema_validated=True)


def _compile_request_grammar(regex: str | None, json_schema: str | None) -> "CompiledGrammar":
    """Compile and so validate a request's grammar once; generation installs it.

    A DFA can take about a second to build. The native compiler releases the
    GIL, so running this in a worker thread keeps the event loop responsive.
    """
    from onyx_cuda import _rust

    if regex is not None:
        return _rust.CompiledGrammar.regex(regex)
    return _rust.CompiledGrammar.json_schema(json_schema)


def _validate_schema_number_precision(value: Any) -> None:
    if isinstance(value, Decimal):
        if not value.is_finite() or Decimal(str(float(value))) != value:
            raise ValueError("JSON schema number loses precision in the HTTP request parser")
    elif isinstance(value, dict):
        for child in value.values():
            _validate_schema_number_precision(child)
    elif isinstance(value, list):
        for child in value:
            _validate_schema_number_precision(child)


def _choice_seed(seed: int, index: int) -> int:
    """Keep choice 0 on the request seed; give each other choice its own stream.

    Reusing one seed would make every sampled choice identical. Hashing, rather
    than seed + index, keeps choice 1 of seed s distinct from choice 0 of s + 1.
    """
    if index == 0:
        return seed
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _generate(arguments: dict[str, Any]):
    from onyx_cuda.speculative import generate_speculative

    return generate_speculative(**arguments)


async def _off_event_loop(fn, *args, executor=None):
    worker = asyncio.get_running_loop().run_in_executor(executor, fn, *args)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Repeated cancellation must not detach live model work from its lock.
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled():
            worker.exception()  # Retrieve a failure even when the caller disconnected.
        raise


async def _generate_off_event_loop(arguments: dict[str, Any], executor=None):
    return await _off_event_loop(_generate, arguments, executor=executor)


def _completion_event_iter(arguments: dict[str, Any], tokenizer, stop: list[str] | None):
    from onyx_cuda.speculative import decode_speculative_events, generate_speculative_events

    return decode_speculative_events(
        generate_speculative_events(**arguments),
        tokenizer,
        stop=stop,
    )


def _generate_until_text_stop(arguments: dict[str, Any], tokenizer, stop: list[str]):
    """Collect one choice, ending inference once decoded text reaches a stop.

    Token-ID stop sequences miss stops the model spells with other tokens.
    """
    events = _completion_event_iter(arguments, tokenizer, stop)
    try:
        for event in events:
            result = getattr(event, "result", None)
            if result is not None:
                return result
        raise RuntimeError("Generation ended without a terminal event")
    finally:
        close = getattr(events, "close", None)
        if close is not None:
            close()


def _sse(data: str) -> str:
    return f"data: {data}\n\n"


def _chunk_json(
    completion_id: str,
    created: int,
    model: str,
    *,
    role: str | None = None,
    content: str | None = None,
    finish_reason: str | None = None,
    usage: UsageInfo | None = None,
    metrics: OnyxMetrics | None = None,
) -> str:
    return ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=ChatCompletionChunkDelta(role=role, content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
        onyx_metrics=metrics,
    ).model_dump_json(exclude={name for name, value in (("usage", usage), ("onyx_metrics", metrics))
                               if value is None})


def _stream_error_payload(error: BaseException) -> str:
    if isinstance(error, ValueError):
        return json.dumps({"error": {"message": str(error), "type": "invalid_request"}})
    if isinstance(error, (OSError, RuntimeError)):
        return json.dumps(
            {
                "error": {
                    "message": "Model or CUDA service unavailable",
                    "type": "service_unavailable",
                }
            }
        )
    return json.dumps({"error": {"message": "Internal server error", "type": "server_error"}})


def _sse_events(request: ChatCompletionRequest, engine, *, gamma: int = GAMMA,
                prompt_token_ids: list[int] | None = None,
                grammar: "CompiledGrammar | None" = None):
    completion_id = f"chatcmpl-{uuid4().hex[:12]}"
    created = int(time())
    model = request.model
    events = None
    try:
        yield _sse(_chunk_json(completion_id, created, model, role="assistant"))
        arguments = prepare_generation(request, engine, gamma=gamma, prompt_token_ids=prompt_token_ids,
                                       grammar=grammar)
        events = _completion_event_iter(arguments, engine.target.tokenizer, request.stop)
        finish_reason = None
        final = None
        json_parts = []
        for event in events:
            result = getattr(event, "result", None)
            if result is not None:
                final = result
                finish_reason = "stop" if result.finish_reason == "eos" else result.finish_reason
                continue
            text = getattr(event, "text", None)
            if text:
                if request.effective_json_schema is not None:
                    json_parts.append(text)
                yield _sse(_chunk_json(completion_id, created, model, content=text))
        if finish_reason is None:
            raise Exception("Generation ended without a terminal event")
        if request.effective_json_schema is not None and finish_reason != "length":
            _validate_json_response(request.effective_json_schema, "".join(json_parts))
        prompt_tokens = len(arguments["prompt_token_ids"])
        usage = UsageInfo(prompt_tokens=prompt_tokens, completion_tokens=len(final.token_ids),
                          total_tokens=prompt_tokens + len(final.token_ids))
        yield _sse(_chunk_json(completion_id, created, model, finish_reason=finish_reason, usage=usage,
                               metrics=_build_metrics(final.timings, request, gamma)))
        yield _sse("[DONE]")
    except Exception as error:
        yield _sse(_stream_error_payload(error))
        yield _sse("[DONE]")
    finally:
        close = getattr(events, "close", None)
        if close is not None:
            close()


async def _stream_chat_completion(app: FastAPI, request: ChatCompletionRequest, engine,
                                  prompt_token_ids: list[int] | None = None, *, gamma: int,
                                  grammar: "CompiledGrammar | None" = None):
    lock = app.state.engine_locks[request.model]
    await lock.acquire()
    cancelled = threading.Event()
    items: queue.Queue[str | None] = queue.Queue(maxsize=app.state.limits.stream_buffer_chunks)

    def put(chunk: str | None) -> bool:
        while not cancelled.is_set():
            try:
                items.put(chunk, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def worker() -> None:
        stream = _sse_events(request, engine, gamma=gamma, prompt_token_ids=prompt_token_ids,
                             grammar=grammar)
        try:
            for chunk in stream:
                if not put(chunk):
                    break
        except Exception as error:
            put(_sse(_stream_error_payload(error)))
            put(_sse("[DONE]"))
        finally:
            stream.close()
            put(None)

    future = None
    try:
        future = app.state.inference_executor.submit(worker)
        while True:
            try:
                chunk = await asyncio.to_thread(items.get, True, 0.05)
            except queue.Empty:
                continue
            if chunk is None:
                break
            yield chunk
    finally:
        cancelled.set()
        # Keep model ownership until the producer has closed its iterator.
        while future is not None and not future.done():
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                continue
        lock.release()


def _build_vocabulary(tokenizer, logits_vocab_size):
    from onyx_cuda.vocabulary import get_token_byte_vocabulary

    return get_token_byte_vocabulary(tokenizer, logits_vocab_size)


async def _invalid_request(_request, error: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(error)})


async def _service_unavailable(_request, _error: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "Model or CUDA service unavailable"},
    )


async def _unexpected_error(_request, _error: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def create_app(
    *,
    engine: Any | None = None,
    load_engine: Callable[[], Any] | None = None,
    gamma: int | None = None,
    replay_backend: str | None = None,
    draft_backend: str | None = None,
    vram_guard: str | None = None,
    target_model: str | None = None,
    target_revision: str | None = None,
    draft_model: str | None = None,
    draft_revision: str | None = None,
) -> FastAPI:
    reject_removed_settings()
    limits = resolve_service_limits()
    from onyx_cuda.replay_backend import resolve_replay_backend
    from onyx_cuda.draft_backend import resolve_draft_backend
    replay_backend = resolve_replay_backend(replay_backend)
    draft_backend = resolve_draft_backend(draft_backend)
    vram_guard = resolve_vram_guard(vram_guard)
    if gamma is None:
        try:
            gamma = int(os.environ.get("ONYX_SPECULATIVE_GAMMA", str(GAMMA)))
        except ValueError as error:
            raise ValueError("ONYX_SPECULATIVE_GAMMA must be a nonnegative integer") from error
    if isinstance(gamma, bool) or not isinstance(gamma, int) or gamma < 0:
        raise ValueError("gamma must be a nonnegative integer (0 disables speculation)")
    model_options = dict(target_model=target_model, target_revision=target_revision,
                         draft_model=draft_model, draft_revision=draft_revision)
    if engine is not None or load_engine is not None:
        if any(value is not None for value in model_options.values()):
            raise ValueError("Model selection cannot be combined with an injected engine or load_engine")
        selection = None
    else:
        selection = resolve_model_selection(**model_options)
    loader = load_engine
    if loader is None:
        loaded = engine
        injected = engine is not None

        def loader() -> Any:
            nonlocal loaded
            if injected:
                if loaded is None:
                    raise RuntimeError("Injected engine already consumed; use load_engine to restart the app")
                # Transfer ownership to app.state. Keeping this closure's copy
                # would retain GPU weights even after lifespan shutdown.
                result, loaded = loaded, None
                return result
            return _load_configured_engine(gamma, selection, vram_guard=vram_guard)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engines = {MODEL_ID: loader()}
        from onyx_cuda.model import describe_model_pair
        from onyx_cuda.replay_backend import prepare_replay_backend, close_replay_backend
        from onyx_cuda.draft_backend import prepare_draft_backend, close_draft_backend

        try:
            app.state.replay_configuration = prepare_replay_backend(
                getattr(getattr(app.state.engines[MODEL_ID], "target", None), "model", None),
                replay_backend if gamma > 0 else "scalar")
            if gamma == 0 and replay_backend != "scalar":
                app.state.replay_configuration.update(requested=replay_backend, reason="speculation is disabled")
            elif replay_backend == "graph" and app.state.replay_configuration["active"] != "graph":
                # auto falls back to scalar recovery; an explicit request does not.
                reason = app.state.replay_configuration.get("reason", "graph recovery is unavailable")
                raise RuntimeError(f"ONYX_REPLAY_BACKEND=graph cannot be satisfied: {reason}")
            app.state.draft_configuration = prepare_draft_backend(
                getattr(getattr(app.state.engines[MODEL_ID], "draft", None), "model", None),
                draft_backend if gamma > 0 else "eager", capacity=limits.context_tokens)
            if gamma == 0 and draft_backend == "graph":
                app.state.draft_configuration.update(requested="graph", reason="speculation is disabled")
        except BaseException:
            app.state.engines.clear()
            _release_cuda_memory()
            raise

        app.state.model_configuration = describe_model_pair(app.state.engines[MODEL_ID])
        logging.getLogger("uvicorn.error").info("Onyx CUDA replay backend: %s",
                                               json.dumps(app.state.replay_configuration))
        logging.getLogger("uvicorn.error").info("Onyx CUDA draft backend: %s",
                                               json.dumps(app.state.draft_configuration))
        logging.getLogger("uvicorn.error").info(
            "Onyx CUDA loaded models: %s; gamma=%s",
            json.dumps(app.state.model_configuration), gamma,
        )
        app.state.engine_locks = {model_id: asyncio.Lock() for model_id in app.state.engines}
        # Reuse CUDA/cuBLAS thread-local state across every generation mode.
        app.state.inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="onyx-inference")
        try:
            yield
        finally:
            app.state.inference_executor.shutdown(wait=True)
            del app.state.inference_executor
            app.state.engine_locks.clear()
            for loaded_engine in app.state.engines.values():
                close_replay_backend(getattr(getattr(loaded_engine, "target", None), "model", None))
                close_draft_backend(getattr(getattr(loaded_engine, "draft", None), "model", None))
            del loaded_engine
            app.state.engines.clear()
            _release_cuda_memory()

    app = FastAPI(
        title="Onyx CUDA API",
        description="OpenAI-shaped API for CUDA grammar-aware speculative decoding",
        version=SERVICE_VERSION,
        lifespan=lifespan,
    )
    app.state.limits = limits
    app.state.speculative_gamma = gamma
    app.add_middleware(RequestCapacityMiddleware, capacity=limits.active_requests)
    app.add_exception_handler(ValueError, _invalid_request)
    app.add_exception_handler(OSError, _service_unavailable)
    app.add_exception_handler(RuntimeError, _service_unavailable)
    app.add_exception_handler(Exception, _unexpected_error)

    @app.get("/")
    async def root():
        from onyx_cuda.replay_backend import replay_backend_status
        from onyx_cuda.draft_backend import draft_backend_status
        engine = app.state.engines[MODEL_ID]
        active_replay = replay_backend_status(
            getattr(getattr(engine, "target", None), "model", None), app.state.replay_configuration)
        active_draft = draft_backend_status(
            getattr(getattr(engine, "draft", None), "model", None), app.state.draft_configuration)
        return {
            "status": "ok",
            "service": "Onyx CUDA API",
            "version": SERVICE_VERSION,
            "speculative_gamma": app.state.speculative_gamma,
            "replay_backend": active_replay,
            "draft_backend": active_draft,
            "models": app.state.model_configuration,
            "limits": {
                "max_output_tokens": limits.output_tokens,
                "max_context_tokens": limits.context_tokens,
                "max_choices": MAX_CHOICES,
                "max_active_requests": limits.active_requests,
                "stream_buffer_chunks": limits.stream_buffer_chunks,
            },
            "endpoints": ["/", "/v1/models", "/v1/chat/completions", "/demo"],
        }

    @app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
    async def demo():
        # A side-by-side race of target-only and speculative runs, built on this API.
        # Read per request, so the page can change without reloading the models.
        return HTMLResponse(files("onyx_cuda").joinpath("demo.html").read_text(encoding="utf-8"))

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "owned_by": "onyx-cuda",
                    "configuration": app.state.model_configuration,
                }
                for model_id in getattr(app.state, "engines", {})
            ],
        }

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def create_chat_completion(request: ChatCompletionRequest, http_request: Request):
        engine = get_engine(app, request.model)
        # Read before the assignment below, which marks the field as set.
        budget_omitted = "max_tokens" not in request.model_fields_set
        if budget_omitted:
            request.max_tokens = min(request.max_tokens, limits.output_tokens)
        if request.max_tokens > limits.output_tokens:
            raise HTTPException(status_code=422, detail=f"max_tokens exceeds output limit {limits.output_tokens}")
        if request.speculative and app.state.speculative_gamma == 0:
            raise HTTPException(status_code=422,
                                detail="speculative=true is unavailable: this server runs the target alone")
        gamma = _request_gamma(request, app.state.speculative_gamma)
        prompt_token_ids = _request_prompt_token_ids(request, engine, context_limit=limits.context_tokens,
                                                     fit_budget=budget_omitted)
        grammar = None
        if request.regex is not None or request.effective_json_schema is not None:
            json_schema = None
            if request.effective_json_schema is not None:
                body = json.loads(await http_request.body(), parse_float=Decimal)
                raw_schema = (
                    body["response_format"]["json_schema"]["schema"]
                    if isinstance(request.response_format, SchemaResponseFormat)
                    else body["json_schema"]
                )
                _validate_schema_number_precision(raw_schema)
                json_schema = json.dumps(request.effective_json_schema)
            # An invalid grammar fails here with 400, before the lock and any SSE.
            # Not the inference executor: rejection must not wait for generation.
            grammar = await asyncio.to_thread(_compile_request_grammar, request.regex, json_schema)
        if request.stream:
            return StreamingResponse(
                _stream_chat_completion(app, request, engine, prompt_token_ids, gamma=gamma,
                                        grammar=grammar),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        async with app.state.engine_locks[request.model]:
            tokenizer = engine.target.tokenizer
            arguments = prepare_generation(request, engine, gamma=gamma, prompt_token_ids=prompt_token_ids,
                                           grammar=grammar)
            prompt_tokens = len(arguments["prompt_token_ids"])
            completion_tokens = 0
            choices = []
            last_timings = None
            result = None

            for index in range(request.n):
                if request.seed is not None:
                    arguments["seed"] = _choice_seed(request.seed, index)
                # Greedy choices are identical, so generate, decode and validate
                # the first and repeat it.
                if result is None or request.temperature > 0:
                    if request.stop:
                        result = await _off_event_loop(
                            _generate_until_text_stop, arguments, tokenizer, request.stop,
                            executor=app.state.inference_executor,
                        )
                    else:
                        result = await _generate_off_event_loop(arguments, app.state.inference_executor)
                    output = tokenizer.decode(result.token_ids, skip_special_tokens=True)
                    truncated = truncate_at_stop(output, request.stop)
                    finish_reason = (
                        "stop"
                        if result.finish_reason == "eos" or truncated != output
                        else result.finish_reason
                    )
                    output = truncated
                    if request.effective_json_schema is not None and result.finish_reason != "length":
                        compact_output = _validate_json_response(request.effective_json_schema, output)
                        if request.compact_json:
                            output = compact_output
                completion_tokens += len(result.token_ids)
                last_timings = result.timings
                choices.append(
                    ChatCompletionChoice(
                        index=index,
                        message=ChatMessage(role="assistant", content=output),
                        finish_reason=finish_reason,
                    )
                )

            return ChatCompletionResponse(
                model=request.model,
                choices=choices,
                usage=UsageInfo(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
                onyx_metrics=_build_metrics(last_timings, request, gamma),
            )

    return app
