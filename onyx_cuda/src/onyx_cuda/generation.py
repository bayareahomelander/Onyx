"""Cached token generation."""

import ctypes
import math
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch
from transformers import PreTrainedModel
from transformers.cache_utils import Cache

from onyx_cuda.cache import CacheState
from onyx_cuda.masking import TokenMask, apply_grammar_mask, grammar_argmax
from onyx_cuda.prefill import prefill
from onyx_cuda.vocabulary import TokenByteVocabulary, get_native_vocabulary

if TYPE_CHECKING:
    from onyx_cuda._rust import CompiledGrammar


class GenerationResult(NamedTuple):
    """past_key_values holds the prompt and every returned token but the last."""

    token_ids: list[int]
    past_key_values: Cache | None
    finish_reason: Literal["eos", "stop", "length"]
    timings: "GenerationTimings | None" = None
    speculation: "SpeculationStats | None" = None


class AcceptedTokenEvent(NamedTuple):
    token_id: int


class GenerationFinishedEvent(NamedTuple):
    result: GenerationResult


class _TextStop(Exception):
    """Ask a suspended token generator to finalize at a decoded-text stop.

    The prefix includes the token completing the stop, which can also contain
    visible text. Throwing this signal at a token yield skips buffered tokens
    and further inference, while letting the producer finalize its metadata.
    """

    def __init__(self, token_ids: list[int]):
        super().__init__("Decoded text reached a stop")
        self.token_ids = list(token_ids)


def _take_ready_tokens(pending: list[int], retain: int = 0) -> list[int]:
    count = max(len(pending) - retain, 0)
    ready = pending[:count]
    del pending[:count]
    return ready


class GenerationTimings(NamedTuple):
    """End-to-end fields are always set; stage and grammar timings need measure."""

    time_to_first_token_seconds: float
    decode_tokens_per_second: float | None
    total_seconds: float
    grammar_compile_seconds: float | None = None
    valid_token_enumeration_seconds: float | None = None
    mask_transfer_seconds: float | None = None
    proposed_token_count: int | None = None
    accepted_proposal_count: int | None = None
    acceptance_rate: float | None = None
    speculative_iteration_count: int | None = None
    draft_seconds: float | None = None
    verify_seconds: float | None = None
    mask_seconds: float | None = None
    verification_replays: int | None = None
    canonical_replay_tokens: int | None = None
    replay_stats: dict | None = None


class SpeculationStats(NamedTuple):
    """Speculative counters; unlike timings, collecting them adds no synchronization."""

    proposed_token_count: int
    accepted_proposal_count: int
    speculative_iteration_count: int
    replay_stats: dict


def _matched_stop_length(token_ids: list[int], stop_sequences: list[list[int]]) -> int:
    return max(
        (
            len(sequence)
            for sequence in stop_sequences
            if sequence and token_ids[-len(sequence) :] == sequence
        ),
        default=0,
    )


_MIN_TEMPERATURE = torch.finfo(torch.float32).tiny


class TokenSampler:
    """Sample tokens at a positive temperature, with one noise row per output position.

    A token is the argmax of probability over exponential noise, which is also
    how torch.multinomial draws one. Rows are drawn in position order and
    indexed by token ID, so a seed gives a position the same noise whether the
    target decodes it alone or verifies it among several draft proposals.
    """

    def __init__(self, temperature: float, top_p: float, seed: int | None, device: torch.device):
        # The floor keeps a tiny temperature from rounding to zero in float32.
        self._temperature = max(temperature, _MIN_TEMPERATURE)
        self._top_p = top_p
        self._generator = None
        if seed is not None:
            self._generator = torch.Generator(device=device)
            self._generator.manual_seed(seed)
        self._noise: dict[int, torch.Tensor] = {}
        self._drawn = 0

    def select(self, logits: torch.Tensor, position: int) -> torch.Tensor:
        """Sample a token ID for each row of logits, the outputs from position on."""
        probabilities = self._probabilities(logits)
        end = position + logits.shape[0]
        for index in range(self._drawn, end):
            row = torch.empty_like(probabilities[0])
            self._noise[index] = row.exponential_(generator=self._generator)
        self._drawn = max(self._drawn, end)
        # Earlier outputs are final. Later ones are sampled again after a
        # rejected proposal, with the same noise and corrected logits.
        self._noise = {index: row for index, row in self._noise.items() if index >= position}
        noise = torch.stack([self._noise[index] for index in range(position, end)])
        return (probabilities / noise).argmax(dim=-1)

    def _probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        # Scale each logit's distance from the largest, which is never positive,
        # so no positive temperature overflows to infinity or NaN.
        logits = logits.float()
        distances = logits - logits.amax(dim=-1, keepdim=True)
        probabilities = torch.softmax(distances / self._temperature, dim=-1)
        if self._top_p < 1:
            ordered, indices = probabilities.sort(dim=-1, descending=True)
            outside = ordered.cumsum(dim=-1) - ordered >= self._top_p
            outside = torch.empty_like(outside).scatter_(-1, indices, outside)
            probabilities = probabilities.masked_fill(outside, 0)
        return probabilities


def select_tokens(logits: torch.Tensor, sampler: TokenSampler | None, position: int) -> torch.Tensor:
    """Select a token ID for each row of logits: the greedy one, or one sampled for its position."""
    return logits.argmax(dim=-1) if sampler is None else sampler.select(logits, position)


def _validate_generation_options(
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None,
) -> None:
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be finite and in (0, 1]")
    if seed is not None and not isinstance(seed, int):
        raise ValueError("seed must be an integer")


def _validate_grammar_request(
    regex: str | None,
    token_byte_vocabulary: TokenByteVocabulary | None,
    json_schema: str | None,
    grammar: "CompiledGrammar | None" = None,
) -> bool:
    if regex is not None and json_schema is not None:
        raise ValueError("regex and json_schema are mutually exclusive")
    grammar_requested = regex is not None or json_schema is not None
    if grammar_requested and token_byte_vocabulary is None:
        raise ValueError("token_byte_vocabulary is required when a grammar is set")
    if grammar is not None:
        # Compiling validated it, as the server does before taking the engine
        # lock; installing it must still constrain to the requested grammar.
        requested = ("regex", regex) if regex is not None else ("json_schema", json_schema)
        if (grammar.kind, grammar.source) != requested:
            raise ValueError("grammar must be compiled from the requested regex or json_schema")
    elif json_schema is not None:
        from onyx_cuda import _rust

        _rust.validate_json_schema(json_schema)
    return grammar_requested


def _validate_json_result(
    json_schema: str, token_byte_vocabulary: TokenByteVocabulary, token_ids: list[int]
) -> None:
    from onyx_cuda import _rust

    text = b"".join(token_byte_vocabulary.token_bytes[token_id] for token_id in token_ids).decode(
        "utf-8"
    )
    # The schema was validated before generation. Skipping its checks avoids
    # rebuilding pattern DFAs, which matching the output does not use.
    _rust.validate_json_output(json_schema, text, schema_validated=True)


def _grammar_choices(constraint, grammar_state: int, eos_token_ids: list[int]) -> list[int]:
    """Return the token IDs selectable after grammar_state.

    A complete match that can still grow (``[0-9]+`` after one digit) also
    permits EOS, so the model rather than the first match decides where output
    ends. An empty list means the match is complete and cannot be extended.
    EOS tokens decode to no bytes, so the grammar never lists them itself.
    Native constraints on CUDA return the same set as a cached device mask.
    """
    choices = getattr(constraint, "choices", None)
    if choices is not None:
        return choices(grammar_state, eos_token_ids)
    valid_token_ids = constraint.get_valid_token_ids(grammar_state)
    if not constraint.is_match_state(grammar_state):
        if not valid_token_ids:
            raise ValueError("Grammar constraint has no valid token continuation")
        return valid_token_ids
    if not valid_token_ids:
        return []
    return [*valid_token_ids, *eos_token_ids]


class _PinnedMaskSlot:
    """One pinned host staging buffer with an event tracking its last H2D copy."""

    __slots__ = ("u8", "bool_view", "buf_view", "event")

    def __init__(self, vocab_size: int):
        self.u8 = torch.empty(vocab_size, dtype=torch.uint8, pin_memory=True)
        self.bool_view = self.u8.view(torch.bool)
        self.buf_view = memoryview(
            (ctypes.c_uint8 * vocab_size).from_address(self.u8.data_ptr())
        ).cast("B")
        self.event: torch.cuda.Event | None = None


class _MaskedGrammar:
    """A native constraint whose selectable tokens are cached device masks.

    The engine caches scans by grammar state and names each exact token set by
    a scan id, so a mask is uploaded once per set, not once per position. The
    cache is bounded; a mask is one byte per vocabulary token.
    """

    _MASK_CAPACITY = 32
    _STAGING_SLOTS = 4
    _SPARSE_VALID_ID_LIMIT = 512

    def __init__(self, constraint, device: torch.device):
        self._constraint = constraint
        self._device = device
        self._vocab_size = constraint.vocab_size()
        self._masks: dict[tuple, tuple[torch.Tensor, torch.Tensor | None, int | None, frozenset[int] | None]] = {}
        self._staging: list[_PinnedMaskSlot] = []
        self._staging_cursor = 0

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._constraint, name)

    def _acquire_staging_slot(self) -> _PinnedMaskSlot:
        for slot in self._staging:
            if slot.event is None or slot.event.query():
                return slot
        if len(self._staging) < self._STAGING_SLOTS:
            slot = _PinnedMaskSlot(self._vocab_size)
            self._staging.append(slot)
            return slot
        slot = self._staging[self._staging_cursor]
        self._staging_cursor = (self._staging_cursor + 1) % self._STAGING_SLOTS
        if slot.event is not None:
            slot.event.synchronize()
        return slot

    def _upload_mask(self, grammar_state: int, eos: tuple[int, ...]) -> torch.Tensor:
        eos_list = list(eos) if eos else []
        if self._device.type != "cuda":
            u8 = torch.empty(self._vocab_size, dtype=torch.uint8)
            buf_view = memoryview(
                (ctypes.c_uint8 * self._vocab_size).from_address(u8.data_ptr())
            ).cast("B")
            self._constraint.fill_blocked_token_mask(grammar_state, buf_view, eos_list)
            return u8.view(torch.bool)
        slot = self._acquire_staging_slot()
        self._constraint.fill_blocked_token_mask(grammar_state, slot.buf_view, eos_list)
        blocked = torch.empty(self._vocab_size, dtype=torch.bool, device=self._device)
        blocked.copy_(slot.bool_view, non_blocking=True)
        if slot.event is None:
            slot.event = torch.cuda.Event()
        slot.event.record(torch.cuda.current_stream(self._device))
        return blocked

    def choices(self, grammar_state: int, eos_token_ids: list[int]):
        scan_id, count, match = self._constraint.scan_state(grammar_state)
        # Same rules and list length as _grammar_choices for plain constraints.
        if not match and not count:
            raise ValueError("Grammar constraint has no valid token continuation")
        if match and not count:
            return []
        eos = tuple(eos_token_ids) if match else ()
        if len(set(eos)) != len(eos):
            # A repeated EOS counts twice in the list form; a mask cannot.
            return [*self._constraint.get_valid_token_ids(grammar_state), *eos]
        key = (scan_id, eos)
        entry = self._masks.pop(key, None)
        total = count + len(eos)
        if entry is None:
            blocked = self._upload_mask(grammar_state, eos)
            valid_ids = None
            single_token = None
            valid_set = None
            if total <= self._SPARSE_VALID_ID_LIMIT:
                ids = self._constraint.get_valid_token_ids(grammar_state)
                all_ids = [*ids, *eos]
                if len(all_ids) == 1:
                    single_token = all_ids[0]
                valid_ids = torch.tensor(all_ids, dtype=torch.long, device=self._device)
                valid_set = frozenset(all_ids)
            entry = (blocked, valid_ids, single_token, valid_set)
            if len(self._masks) >= self._MASK_CAPACITY:
                del self._masks[next(iter(self._masks))]
        self._masks[key] = entry
        blocked, valid_ids, single_token, valid_set = entry
        return TokenMask(
            blocked, total, valid_ids=valid_ids, single_token=single_token, valid_set=valid_set
        )

    def prefetch(self, grammar_state: int) -> None:
        """Fill the engine's scan cache now, typically while the GPU is busy."""
        self._constraint.scan_valid_tokens(grammar_state)


def _initialize_grammar_constraint(
    logits_vocab_size: int,
    regex: str | None,
    token_byte_vocabulary: TokenByteVocabulary,
    json_schema: str | None,
    device: torch.device | None = None,
    grammar: "CompiledGrammar | None" = None,
):
    from onyx_cuda import _rust

    token_bytes = token_byte_vocabulary.token_bytes
    if len(token_bytes) != logits_vocab_size:
        raise ValueError("token_byte_vocabulary must match the model logits width")
    native_vocab = get_native_vocabulary(token_byte_vocabulary)
    constraint = _rust.GrammarConstraint(native_vocab)
    if grammar is not None:
        constraint.install_grammar(grammar)
    elif json_schema is not None:
        constraint.compile_json_schema(json_schema)
    else:
        constraint.compile_regex(regex)
    if device is not None and device.type == "cuda":
        constraint = _MaskedGrammar(constraint, device)
    return constraint, constraint.init_state()


def generate_token_events(
    model: PreTrainedModel,
    prompt_token_ids: list[int],
    max_tokens: int,
    eos_token_ids: int | list[int],
    stop_sequences: list[list[int]] | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    measure: bool = False,
    regex: str | None = None,
    token_byte_vocabulary: TokenByteVocabulary | None = None,
    json_schema: str | None = None,
    grammar: "CompiledGrammar | None" = None,
) -> Iterator[AcceptedTokenEvent | GenerationFinishedEvent]:
    """Generate at most max_tokens with greedy or top-p sampling.

    grammar, when given, is regex or json_schema already compiled with
    ``_rust.CompiledGrammar``; it is installed rather than compiled again.
    """
    _validate_generation_options(max_tokens, temperature, top_p, seed)
    grammar_requested = _validate_grammar_request(regex, token_byte_vocabulary, json_schema, grammar)

    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    stop_sequences = stop_sequences or []

    generated: list[int] = []
    pending: list[int] = []
    retain = max((len(stop) for stop in stop_sequences if stop), default=1) - 1
    finish_reason: Literal["eos", "stop", "length"] = "length"
    time_to_first_token = None
    grammar_compile_seconds = None
    valid_token_enumeration_seconds = None
    mask_transfer_seconds = None
    # End-to-end timings are always recorded: reading each selected token
    # already synchronizes. Only measure adds the per-stage synchronizations.
    if measure:
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    started_at = time.perf_counter()

    constraint = None
    grammar_state = None
    grammar_choices = None

    def choices_after(state):
        nonlocal valid_token_enumeration_seconds
        enumeration_started_at = time.perf_counter() if measure else None
        choices = _grammar_choices(constraint, state, eos_token_ids)
        if enumeration_started_at is not None:
            valid_token_enumeration_seconds += time.perf_counter() - enumeration_started_at
        return choices

    try:
        result = prefill(model, prompt_token_ids)
        logits = result.logits
        cache = CacheState.from_prefill(result.past_key_values, result.logits.device)
        if grammar_requested:
            compile_started_at = time.perf_counter() if measure else None
            constraint, grammar_state = _initialize_grammar_constraint(
                logits.shape[-1],
                regex,
                token_byte_vocabulary,
                json_schema,
                logits.device,
                grammar,
            )
            if compile_started_at is not None:
                grammar_compile_seconds = time.perf_counter() - compile_started_at
                valid_token_enumeration_seconds = 0.0
                mask_transfer_seconds = 0.0

        sampler = TokenSampler(temperature, top_p, seed, logits.device) if temperature > 0 else None
        for step in range(max_tokens):
            token_id = None
            if constraint is not None:
                if grammar_choices is None:
                    grammar_choices = choices_after(grammar_state)
                if not grammar_choices:
                    finish_reason = "stop"
                    break
                if measure:
                    torch.cuda.synchronize(logits.device)
                    mask_started_at = time.perf_counter()
                if sampler is None:
                    token_id = grammar_argmax(logits, grammar_choices)
                else:
                    logits = apply_grammar_mask(logits, grammar_choices)
                grammar_choices = None
                if measure:
                    torch.cuda.synchronize(logits.device)
                    mask_transfer_seconds += time.perf_counter() - mask_started_at

            if token_id is None:
                token_id = select_tokens(logits, sampler, step)
            token = token_id.item()
            if time_to_first_token is None:
                time_to_first_token = time.perf_counter() - started_at
            generated.append(token)
            pending.append(token)

            if constraint is not None and token not in eos_token_ids:
                previous_state = grammar_state
                grammar_state = constraint.advance_state(grammar_state, token)
                constraint.release_state(previous_state)
                if constraint.is_match_state(grammar_state):
                    # Decide now whether this complete match can grow, so a
                    # finished output does not pay for another forward pass.
                    grammar_choices = choices_after(grammar_state)
                    if not grammar_choices:
                        finish_reason = "stop"
                        break

            matched_stop_length = _matched_stop_length(generated, stop_sequences)
            if matched_stop_length:
                del generated[-matched_stop_length:]
                del pending[-matched_stop_length:]
                # The stop's earlier tokens are already in KV; drop them so the
                # last returned token stays outside KV, as at any other finish.
                cache.crop(len(prompt_token_ids) + max(len(generated) - 1, 0))
                finish_reason = "stop"
                break
            if token in eos_token_ids:
                finish_reason = "eos"
                break
            for ready_token in _take_ready_tokens(pending, retain):
                yield AcceptedTokenEvent(ready_token)
            if step + 1 == max_tokens:
                break

            with torch.inference_mode():
                logits = cache.extend(model, token_id[:, None])[:, -1, :]
        for ready_token in _take_ready_tokens(pending):
            yield AcceptedTokenEvent(ready_token)
    except _TextStop as stop:
        generated = stop.token_ids
        finish_reason = "stop"
        # As in ordinary generation, the last returned token is not in KV yet.
        cache.crop(len(prompt_token_ids) + len(generated) - 1)
    finally:
        if constraint is not None and grammar_state is not None:
            constraint.release_state(grammar_state)

    if json_schema is not None and finish_reason != "length":
        _validate_json_result(json_schema, token_byte_vocabulary, generated)

    timings = None
    if time_to_first_token is not None:
        # The last token was read from the GPU; no generation work is queued.
        total_seconds = time.perf_counter() - started_at
        decode_seconds = total_seconds - time_to_first_token
        decode_token_count = max(len(generated) - 1, 0)
        decode_tokens_per_second = (
            decode_token_count / decode_seconds
            if decode_token_count and decode_seconds > 0
            else None
        )
        timings = GenerationTimings(
            time_to_first_token_seconds=time_to_first_token,
            decode_tokens_per_second=decode_tokens_per_second,
            total_seconds=total_seconds,
            grammar_compile_seconds=grammar_compile_seconds,
            valid_token_enumeration_seconds=(valid_token_enumeration_seconds),
            mask_transfer_seconds=mask_transfer_seconds,
        )

    yield GenerationFinishedEvent(
        GenerationResult(generated, cache.past_key_values, finish_reason, timings)
    )


def generate_tokens(
    model: PreTrainedModel,
    prompt_token_ids: list[int],
    max_tokens: int,
    eos_token_ids: int | list[int],
    stop_sequences: list[list[int]] | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    measure: bool = False,
    regex: str | None = None,
    token_byte_vocabulary: TokenByteVocabulary | None = None,
    json_schema: str | None = None,
    grammar: "CompiledGrammar | None" = None,
) -> GenerationResult:
    """Collect the same incremental loop used by sampled streaming."""
    events = generate_token_events(
        model,
        prompt_token_ids,
        max_tokens,
        eos_token_ids,
        stop_sequences=stop_sequences,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        measure=measure,
        regex=regex,
        token_byte_vocabulary=token_byte_vocabulary,
        json_schema=json_schema,
        grammar=grammar,
    )
    try:
        for event in events:
            if isinstance(event, GenerationFinishedEvent):
                return event.result
        raise RuntimeError("Generation ended without a terminal event")
    finally:
        events.close()
