"""Fixed-gamma speculative token generation through one event loop."""

import time
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch
from transformers import PreTrainedModel

from onyx_cuda.cache import CacheState
from onyx_cuda.numerics import (
    GreedyCheckpoint,
    ambiguous_logits,
    mask_rows,
    select_and_check_masked,
    select_and_check_unconstrained,
)
from onyx_cuda.generation import (
    AcceptedTokenEvent,
    GenerationFinishedEvent,
    _take_ready_tokens,
    GenerationResult,
    GenerationTimings,
    SpeculationStats,
    TokenSampler,
    _grammar_choices,
    _initialize_grammar_constraint,
    _matched_stop_length,
    _validate_grammar_request,
    _validate_generation_options,
    _validate_json_result,
    _TextStop,
    generate_token_events,
    select_tokens,
)
from onyx_cuda.masking import TokenMask, apply_grammar_mask, grammar_argmax
from onyx_cuda.prefill import prefill
from onyx_cuda.vocabulary import TokenByteVocabulary

_default_prefill = prefill
_default_grammar_argmax = grammar_argmax

# Internal zero-lag drafting defaults (no new public env vars).
_CONFIDENCE_THRESHOLD: float | None = 0.35
_MAX_CONFIDENCE_GAMMA: int = 23
_ENABLE_PROMPT_LOOKUP: bool = True
_PROMPT_LOOKUP_PRE_MIN_N: int = 5
# Draft steps a sampled request can lose before the target finishes it alone. An
# accepted token saves a target step, which costs about four draft steps or more.
_SAMPLED_DRAFT_CREDIT: int = 24
_ACCEPTED_TOKEN_CREDIT: int = 4


def _forced_token_id(choices) -> int | None:
    """Return the unique legal token ID when a grammar state allows exactly one token."""
    if choices is None:
        return None
    if isinstance(choices, TokenMask):
        if choices.count != 1:
            return None
        if choices.single_token is not None:
            return choices.single_token
        return next(iter(choices))
    if len(choices) == 1:
        return choices[0]
    return None


def _token_and_prob_from_logits(logits: torch.Tensor) -> tuple[int, float]:
    """Return (greedy_token_id, softmax_probability) in one device sync."""
    lf = logits.reshape(-1).float()
    max_val, token_idx = lf.max(dim=-1)
    prob = torch.exp(max_val - torch.logsumexp(lf, dim=-1))
    tok_f, prob_f = torch.stack((token_idx.double(), prob.double())).tolist()
    return int(tok_f), float(prob_f)


class _NgramIndex:
    """O(1) incremental 3-gram index over prompt + generated tokens."""

    __slots__ = ("tokens", "_index", "_indexed_until")

    def __init__(self, initial_tokens: Sequence[int]):
        self.tokens: list[int] = list(initial_tokens)
        self._index: dict[tuple[int, int, int], int] = {}
        self._indexed_until: int = 0
        self._advance_index()

    def _advance_index(self) -> None:
        # Index trigrams ending strictly before the final token so querying the
        # current suffix always finds an earlier occurrence.
        toks = self.tokens
        limit = len(toks) - 1
        start = max(2, self._indexed_until)
        if start < limit:
            idx = self._index
            for i in range(start, limit):
                idx[(toks[i - 2], toks[i - 1], toks[i])] = i
            self._indexed_until = limit

    def extend(self, new_tokens: Sequence[int]) -> None:
        if new_tokens:
            self.tokens.extend(new_tokens)
            self._advance_index()

    def lookup(self, *, min_n: int, max_k: int) -> list[int]:
        if max_k <= 0 or min_n < 3:
            return []
        toks = self.tokens
        total_len = len(toks)
        if total_len <= min_n:
            return []
        key = (toks[total_len - 3], toks[total_len - 2], toks[total_len - 1])
        match_end = self._index.get(key)
        if match_end is None:
            return []
        matched = 3
        while matched < min_n:
            a = match_end - matched
            b = total_len - 1 - matched
            if a < 0 or toks[a] != toks[b]:
                return []
            matched += 1
        start = match_end + 1
        if start >= total_len:
            return []
        end = min(start + max_k, total_len)
        return toks[start:end]

if TYPE_CHECKING:
    from onyx_cuda._rust import CompiledGrammar


class ProposalResult(NamedTuple):
    token_ids: list[int]
    # Draft length with every token before the current one consumed; a
    # rejection crops to this plus the accepted tokens and the current one.
    draft_cache_length_before: int
    draft_cache_length_after: int
    # Grammar state after the last proposed token, when it is not EOS.
    grammar_state: int | None = None
    # Intermediate grammar states after each non-EOS proposed token, reused by
    # verification for accepted proposals instead of re-advancing.
    grammar_states: tuple[int, ...] = ()
    # Selectable token choices computed at each draft position (plus a trailing
    # entry after the last proposed token when already scanned on a match state).
    grammar_choices: tuple = ()


class VerificationResult(NamedTuple):
    token_ids: list[int]
    accepted_proposal_count: int


class TextDeltaEvent(NamedTuple):
    text: str


def _flush_stream_text(pending: str, stop: list[str] | None) -> tuple[str, str, bool]:
    active_stops = [sequence for sequence in (stop or []) if sequence]
    if not active_stops:
        return pending, "", False

    positions = [pending.find(sequence) for sequence in active_stops]
    positions = [position for position in positions if position >= 0]
    if positions:
        return pending[: min(positions)], "", True

    # Only a suffix matching a stop's prefix can become a stop in a later chunk.
    retain = 0
    for sequence in active_stops:
        for length in range(min(len(pending), len(sequence) - 1), retain, -1):
            if pending.endswith(sequence[:length]):
                retain = length
                break
    split = len(pending) - retain
    return pending[:split], pending[split:], False


def _synchronize_device(device) -> None:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_grammar_choices(
    constraint,
    grammar_state: int,
    eos_token_ids: list[int],
    mask_times: list[float] | None = None,
) -> list[int]:
    started_at = time.perf_counter() if mask_times is not None else None
    choices = _grammar_choices(constraint, grammar_state, eos_token_ids)
    if started_at is not None:
        mask_times.append(time.perf_counter() - started_at)
    return choices


def _grammar_token(
    choices: list[int],
    logits: torch.Tensor,
    mask_times: list[float] | None = None,
    sampler: TokenSampler | None = None,
    position: int = 0,
):
    if mask_times is not None:
        if logits.device.type == "cuda":
            torch.cuda.synchronize(logits.device)
        started_at = time.perf_counter()
    if sampler is None:
        token_id = grammar_argmax(logits, choices)
    else:
        token_id = sampler.select(apply_grammar_mask(logits, choices), position)
    if mask_times is not None:
        if logits.device.type == "cuda":
            torch.cuda.synchronize(logits.device)
        mask_times.append(time.perf_counter() - started_at)
    return token_id


def _advance_grammar_state(
    constraint,
    grammar_state: int,
    token_id: int,
    live_grammar_states: set[int],
) -> int:
    next_state = constraint.advance_state(grammar_state, token_id)
    live_grammar_states.add(next_state)
    return next_state


def _release_grammar_states(constraint, states: list[int], live_grammar_states: set[int]) -> None:
    states = list(dict.fromkeys(states))
    if states:
        constraint.release_states(states)
        live_grammar_states.difference_update(states)


def _is_token_in_choices(token: int, choices) -> bool:
    """Check whether token is selectable in choices without GPU sync where possible."""
    if not choices:
        return False
    if isinstance(choices, TokenMask):
        if choices.valid_set is not None:
            return token in choices.valid_set
        if choices.single_token is not None:
            return token == choices.single_token
        if 0 <= token < choices.blocked.shape[-1]:
            return not bool(choices.blocked[token].item())
        return False
    return token in choices


def propose_tokens(
    draft_model: PreTrainedModel,
    draft_cache: CacheState,
    generated_token_ids: list[int],
    gamma: int,
    remaining_tokens: int,
    eos_token_ids: int | list[int],
    stop_sequences: list[list[int]] | None = None,
    *,
    grammar_constraint=None,
    grammar_state: int | None = None,
    live_grammar_states: set[int] | None = None,
    mask_times: list[float] | None = None,
    grammar_choices: list[int] | None = None,
    unconsumed: int = 1,
    confidence_threshold: float | None = None,
    max_gamma: int | None = None,
    ngram_index: _NgramIndex | None = None,
) -> ProposalResult:
    """Greedily propose tokens after the target-selected current token.

    grammar_choices, when given, are the selectable tokens after grammar_state.
    unconsumed counts the trailing generated tokens the draft cache has not
    consumed: the current token, preceded by any deferred or last-accepted
    tokens. The first non-forced draft step consumes them together.
    """
    if not generated_token_ids:
        raise ValueError("draft proposal requires a target-selected token")
    if not 1 <= unconsumed <= len(generated_token_ids):
        raise ValueError("unconsumed must count from one to every generated token")
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    stop_sequences = stop_sequences or []
    start_length = draft_cache.length
    before = start_length + unconsumed - 1
    if grammar_constraint is not None:
        if grammar_state is None or live_grammar_states is None:
            raise ValueError("grammar state tracking is required")
        if grammar_choices is None:
            grammar_choices = _timed_grammar_choices(
                grammar_constraint, grammar_state, eos_token_ids, mask_times
            )
        if not grammar_choices:
            return ProposalResult([], before, start_length)
    if generated_token_ids[-1] in eos_token_ids or _matched_stop_length(
        generated_token_ids, stop_sequences
    ):
        return ProposalResult([], before, start_length)

    proposed: list[int] = []
    draft_states: list[int] = []
    draft_choices: list = []
    pending_draft: list[int] = list(generated_token_ids[-unconsumed:])
    draft_grammar_state = grammar_state
    choices = grammar_choices
    supports_last_only = bool(getattr(draft_cache, "supports_last_only", False))
    supports_token_list = bool(getattr(draft_cache, "supports_token_list", False))
    cap = gamma if max_gamma is None else max(gamma, max_gamma)
    steps = min(cap, remaining_tokens)
    use_extend_token = grammar_constraint is None and hasattr(draft_cache, "extend_token")
    use_extend_token_prob = (
        grammar_constraint is None
        and confidence_threshold is not None
        and hasattr(draft_cache, "extend_token_and_prob")
    )
    use_extend_grammar_token = (
        grammar_constraint is not None
        and grammar_argmax is _default_grammar_argmax
        and mask_times is None
        and hasattr(draft_cache, "extend_grammar_token")
    )

    def _append_lookup_candidates(candidates: Sequence[int]) -> bool:
        nonlocal draft_grammar_state, choices
        added_any = False
        for candidate in candidates:
            if len(proposed) >= steps:
                break
            if grammar_constraint is not None:
                if choices is None:
                    choices = _timed_grammar_choices(
                        grammar_constraint, draft_grammar_state, eos_token_ids, mask_times
                    )
                if not _is_token_in_choices(candidate, choices):
                    break
                draft_choices.append(choices)
                choices = None
            proposed.append(candidate)
            pending_draft.append(candidate)
            added_any = True
            if candidate in eos_token_ids:
                break
            if grammar_constraint is not None:
                draft_grammar_state = _advance_grammar_state(
                    grammar_constraint,
                    draft_grammar_state,
                    candidate,
                    live_grammar_states,
                )
                draft_states.append(draft_grammar_state)
                if grammar_constraint.is_match_state(draft_grammar_state):
                    choices = _timed_grammar_choices(
                        grammar_constraint, draft_grammar_state, eos_token_ids, mask_times
                    )
                    if not choices:
                        break
            if _matched_stop_length(generated_token_ids + proposed, stop_sequences):
                break
        return added_any

    # High-precision pre-draft lookup for long exact repeats/extractions (0 draft steps).
    if ngram_index is not None and steps > 0:
        pre_candidates = ngram_index.lookup(min_n=_PROMPT_LOOKUP_PRE_MIN_N, max_k=steps)
        if pre_candidates and _append_lookup_candidates(pre_candidates):
            if grammar_constraint is not None and proposed and choices is not None:
                draft_choices.append(choices)
            final_state = (
                draft_grammar_state
                if grammar_constraint is not None and proposed and proposed[-1] not in eos_token_ids
                else None
            )
            return ProposalResult(
                proposed,
                before,
                draft_cache.length,
                final_state,
                tuple(draft_states),
                tuple(draft_choices),
            )

    cum_prob = 1.0
    with torch.inference_mode():
        for _ in range(steps):
            forced: int | None = None
            if grammar_constraint is not None:
                if choices is None:
                    choices = _timed_grammar_choices(
                        grammar_constraint, draft_grammar_state, eos_token_ids, mask_times
                    )
                forced = _forced_token_id(choices)
            if forced is not None:
                # Only one token is legal: skip the draft forward and defer KV catch-up.
                draft_choices.append(choices)
                choices = None
                token = forced
                step_prob = 1.0
                pending_draft.append(token)
            else:
                step_input = (
                    pending_draft
                    if supports_token_list
                    else torch.tensor([pending_draft], device=draft_cache.device)
                )
                pending_draft = []
                if use_extend_token_prob:
                    token, step_prob = draft_cache.extend_token_and_prob(draft_model, step_input)
                elif use_extend_token and confidence_threshold is None:
                    token = draft_cache.extend_token(draft_model, step_input).item()
                    step_prob = 1.0
                elif use_extend_grammar_token:
                    draft_choices.append(choices)
                    token, step_prob = draft_cache.extend_grammar_token(
                        draft_model, step_input, choices
                    )
                    choices = None
                else:
                    input_ids = (
                        torch.tensor([step_input], device=draft_cache.device)
                        if supports_token_list
                        else step_input
                    )
                    if supports_last_only:
                        logits = draft_cache.extend(draft_model, input_ids, last_only=True)
                    else:
                        logits = draft_cache.extend(draft_model, input_ids)[:, -1, :]
                    if grammar_constraint is not None:
                        draft_choices.append(choices)
                        if (
                            confidence_threshold is not None
                            and grammar_argmax is _default_grammar_argmax
                            and mask_times is None
                        ):
                            masked = apply_grammar_mask(logits, choices)
                            token, step_prob = _token_and_prob_from_logits(masked)
                        else:
                            token = _grammar_token(choices, logits, mask_times).item()
                            step_prob = 1.0
                        choices = None
                    else:
                        if confidence_threshold is not None:
                            token, step_prob = _token_and_prob_from_logits(logits)
                        else:
                            token = logits.argmax(dim=-1).item()
                            step_prob = 1.0
                pending_draft = [token]

            proposed.append(token)
            if token in eos_token_ids:
                break
            if grammar_constraint is not None:
                draft_grammar_state = _advance_grammar_state(
                    grammar_constraint,
                    draft_grammar_state,
                    token,
                    live_grammar_states,
                )
                draft_states.append(draft_grammar_state)
                if grammar_constraint.is_match_state(draft_grammar_state):
                    choices = _timed_grammar_choices(
                        grammar_constraint, draft_grammar_state, eos_token_ids, mask_times
                    )
                    if not choices:
                        break
            if _matched_stop_length(generated_token_ids + proposed, stop_sequences):
                break
            if confidence_threshold is not None:
                cum_prob *= step_prob
                if cum_prob < confidence_threshold:
                    break

    if grammar_constraint is not None and proposed and choices is not None:
        draft_choices.append(choices)
    final_state = (draft_grammar_state if grammar_constraint is not None and proposed
                   and proposed[-1] not in eos_token_ids else None)
    return ProposalResult(
        proposed,
        before,
        draft_cache.length,
        final_state,
        tuple(draft_states),
        tuple(draft_choices),
    )


def _verify_proposal(
    draft_cache: CacheState,
    target_model: PreTrainedModel,
    target_cache: CacheState,
    current_token_id: int,
    proposal: ProposalResult,
    *,
    grammar_constraint=None,
    grammar_state: int | None = None,
    live_grammar_states: set[int] | None = None,
    mask_times: list[float] | None = None,
    checkpoint: GreedyCheckpoint | None = None,
    generated_token_ids: list[int] | None = None,
    eos_token_ids: Sequence[int] = (),
    grammar_choices: list[int] | None = None,
    sampler: TokenSampler | None = None,
) -> tuple[VerificationResult, list[int]]:
    """Verify every proposal position in one target forward.

    The target selects its own token at each position, greedily or with the
    sampler, and a proposal is accepted only where it is the same token.
    Grammar states are returned for each verified token except a final EOS.
    """
    # The output position of the first token selected here.
    first_output = len(generated_token_ids or ())
    omit_terminal = (
        len(proposal.token_ids) >= 2
        and (
            proposal.token_ids[-1] in eos_token_ids
            or (
                grammar_constraint is not None
                and len(proposal.grammar_choices) == len(proposal.token_ids) + 1
                and not proposal.grammar_choices[-1]
            )
        )
    ) or (
        len(proposal.token_ids) == 1
        and grammar_constraint is not None
        and len(proposal.grammar_choices) == 2
        and _forced_token_id(proposal.grammar_choices[0]) is not None
        and not proposal.grammar_choices[-1]
    )
    verify_tokens = (
        [current_token_id, *proposal.token_ids[:-1]]
        if omit_terminal
        else [current_token_id, *proposal.token_ids]
    )
    input_ids = torch.tensor(
        [verify_tokens],
        device=target_cache.attention_mask.device,
    )
    target_length_before = target_cache.length
    if checkpoint is not None:
        checkpoint.before_forward(input_ids)
    with torch.inference_mode():
        target_logits = target_cache.extend(target_model, input_ids)
    prefetch = getattr(grammar_constraint, "prefetch", None)
    candidate_choices: list = []
    bonus_error: ValueError | None = None
    use_batched_masks = False
    active_masks: list[TokenMask] = []
    if grammar_constraint is not None:
        if grammar_state is None or live_grammar_states is None:
            raise ValueError("grammar state tracking is required")
        if proposal.grammar_choices:
            candidate_choices = list(proposal.grammar_choices)
        elif grammar_choices is not None:
            candidate_choices = [grammar_choices]
        need_bonus_choices = (
            proposal.grammar_state is not None
            and len(candidate_choices) == len(proposal.token_ids)
        )
        if prefetch is not None and need_bonus_choices:
            # The draft never scans the state after its last token, which the final
            # verification position needs. Scanning it now overlaps the target
            # forward; the verifier's own scan of that state is then a cache hit.
            started_at = time.perf_counter() if mask_times is not None else None
            prefetch(proposal.grammar_state)
            if started_at is not None:
                mask_times.append(time.perf_counter() - started_at)
        if not candidate_choices:
            grammar_choices = _timed_grammar_choices(
                grammar_constraint, grammar_state, eos_token_ids, mask_times
            )
            candidate_choices = [grammar_choices]
        vocab_width = target_logits.shape[-1]
        if (
            grammar_argmax is _default_grammar_argmax
            and candidate_choices
            and all(
                isinstance(item, TokenMask) and item.blocked.shape[-1] == vocab_width
                for item in candidate_choices
                if item
            )
        ):
            if need_bonus_choices:
                try:
                    bonus = _timed_grammar_choices(
                        grammar_constraint, proposal.grammar_state, eos_token_ids, mask_times
                    )
                except ValueError as error:
                    bonus_error = error
                else:
                    candidate_choices.append(bonus)
            all_masks_valid = True
            for item in candidate_choices:
                if not item:
                    break
                if not (isinstance(item, TokenMask) and item.blocked.shape[-1] == vocab_width):
                    all_masks_valid = False
                    break
                active_masks.append(item)
            use_batched_masks = all_masks_valid

    replayed = False
    for attempt in range(2):
        verified_token_ids: list[int]
        verified_grammar_states: list[int] = []
        newly_created_states: list[int] = []
        need_guard = (
            attempt == 0
            and checkpoint is not None
            and not checkpoint.disabled
            and not checkpoint.target_is_canonical
            and target_logits.dtype in (torch.float16, torch.bfloat16)
        )
        is_ambiguous = False
        ambiguous_flags = None
        if grammar_constraint is None:
            if need_guard:
                target_token_ids, ambiguous_flags = select_and_check_unconstrained(target_logits)
            else:
                target_token_ids = select_tokens(target_logits[0], sampler, first_output).tolist()
                ambiguous_flags = None
            accepted = 0
            for proposed, target in zip(proposal.token_ids, target_token_ids):
                if proposed != target:
                    break
                accepted += 1
            if accepted < len(target_token_ids):
                verified_token_ids = proposal.token_ids[:accepted] + [target_token_ids[accepted]]
            else:
                verified_token_ids = list(proposal.token_ids[:accepted])
            if ambiguous_flags is not None:
                is_ambiguous = any(ambiguous_flags[: len(verified_token_ids)])
        elif use_batched_masks:
            accepted = 0
            verify_grammar_state = grammar_state
            verified_token_ids = []
            active_count = min(len(active_masks), target_logits.shape[1])
            if active_count > 0:
                if mask_times is not None:
                    if target_logits.device.type == "cuda":
                        torch.cuda.synchronize(target_logits.device)
                    started_at = time.perf_counter()
                if sampler is None:
                    target_token_ids, ambiguous_flags = select_and_check_masked(
                        target_logits, active_masks[:active_count], check_ambiguity=need_guard
                    )
                else:
                    masked = mask_rows(target_logits, active_masks[:active_count])
                    target_token_ids = sampler.select(masked, first_output).tolist()
                if mask_times is not None:
                    if target_logits.device.type == "cuda":
                        torch.cuda.synchronize(target_logits.device)
                    mask_times.append(time.perf_counter() - started_at)
            else:
                target_token_ids, ambiguous_flags = [], []
            for position in range(len(proposal.token_ids) + 1):
                if position >= active_count:
                    if bonus_error is not None and position == len(proposal.token_ids):
                        if need_guard and any(ambiguous_flags[: len(verified_token_ids)]):
                            is_ambiguous = True
                            break
                        raise bonus_error
                    break
                target = target_token_ids[position]
                verified_token_ids.append(target)
                proposed = (
                    proposal.token_ids[position] if position < len(proposal.token_ids) else None
                )
                if target in eos_token_ids:
                    if target == proposed:
                        accepted += 1
                    break
                if target == proposed and position < len(proposal.grammar_states):
                    verify_grammar_state = proposal.grammar_states[position]
                    verified_grammar_states.append(verify_grammar_state)
                    accepted += 1
                else:
                    if need_guard and any(ambiguous_flags[: len(verified_token_ids)]):
                        is_ambiguous = True
                        break
                    verify_grammar_state = _advance_grammar_state(
                        grammar_constraint,
                        verify_grammar_state,
                        target,
                        live_grammar_states,
                    )
                    verified_grammar_states.append(verify_grammar_state)
                    newly_created_states.append(verify_grammar_state)
                    break
            if need_guard and not is_ambiguous:
                is_ambiguous = any(ambiguous_flags[: len(verified_token_ids)])
        else:
            accepted = 0
            verify_grammar_state = grammar_state
            verified_token_ids = []
            position_choices = []
            # The final position selects the correction or bonus token.
            for position in range(len(proposal.token_ids) + 1):
                if position < len(candidate_choices):
                    choices = candidate_choices[position]
                else:
                    choices = _timed_grammar_choices(
                        grammar_constraint, verify_grammar_state, eos_token_ids, mask_times
                    )
                    candidate_choices.append(choices)
                if not choices:
                    break
                forced_target = _forced_token_id(choices)
                if forced_target is not None:
                    target = forced_target
                else:
                    target = _grammar_token(
                        choices, target_logits[:, position, :], mask_times,
                        sampler, first_output + position,
                    ).item()
                position_choices.append(choices)
                verified_token_ids.append(target)
                proposed = (
                    proposal.token_ids[position] if position < len(proposal.token_ids) else None
                )
                if target in eos_token_ids:
                    # EOS ends the output and never advances the grammar.
                    if target == proposed:
                        accepted += 1
                    break
                if target == proposed and position < len(proposal.grammar_states):
                    verify_grammar_state = proposal.grammar_states[position]
                    verified_grammar_states.append(verify_grammar_state)
                    accepted += 1
                else:
                    verify_grammar_state = _advance_grammar_state(
                        grammar_constraint,
                        verify_grammar_state,
                        target,
                        live_grammar_states,
                    )
                    verified_grammar_states.append(verify_grammar_state)
                    newly_created_states.append(verify_grammar_state)
                    break
            if need_guard:
                is_ambiguous = ambiguous_logits(
                    target_logits, len(verified_token_ids), position_choices
                )
        if is_ambiguous:
            if grammar_constraint is not None:
                _release_grammar_states(
                    grammar_constraint, newly_created_states, live_grammar_states
                )
            confirmed_prefix = 0
            if ambiguous_flags is not None:
                for pos in range(min(len(verified_token_ids), len(ambiguous_flags))):
                    if ambiguous_flags[pos]:
                        confirmed_prefix = pos + 1
                        break
            if confirmed_prefix >= 2:
                target_logits = checkpoint.replay(
                    target_cache, input_ids, generated_token_ids, confirmed_prefix=confirmed_prefix
                )
            else:
                target_logits = checkpoint.replay(target_cache, input_ids, generated_token_ids)
            replayed = True
            continue
        break

    target_crop = target_length_before + min(accepted + 1, len(verify_tokens))
    if target_cache.length > target_crop:
        target_cache.crop(target_crop)
    # After a full acceptance or deferred draft tokens (forced grammar / lookup),
    # draft_cache may already be at or behind before + accepted + 1; only crop
    # rejected draft tokens beyond that boundary.
    if accepted < len(proposal.token_ids):
        draft_crop = proposal.draft_cache_length_before + accepted + 1
        if draft_cache.length > draft_crop:
            draft_cache.crop(draft_crop)
    if replayed and accepted < target_logits.shape[1]:
        checkpoint.commit(target_cache, input_ids, accepted, target_logits)
    return (
        VerificationResult(verified_token_ids, accepted),
        verified_grammar_states,
    )


def verify_proposal(
    draft_cache: CacheState,
    target_model: PreTrainedModel,
    target_cache: CacheState,
    current_token_id: int,
    proposal: ProposalResult,
) -> VerificationResult:
    """Verify every proposal position in one target forward."""
    return _verify_proposal(
        draft_cache,
        target_model,
        target_cache,
        current_token_id,
        proposal,
    )[0]


def _start_draft_cache(draft_model, prompt_token_ids, max_tokens):
    """Prefill the draft KV cache without computing unused lm_head logits."""
    if prefill is _default_prefill:
        draft_prefill = prefill(draft_model, prompt_token_ids, compute_logits=False)
    else:
        draft_prefill = prefill(draft_model, prompt_token_ids)
    backend = getattr(draft_model, "_onyx_draft_backend", None)
    cache = (backend.start(draft_prefill.past_key_values, len(prompt_token_ids) + max_tokens)
             if backend is not None else None)
    if cache is None:
        device = (
            draft_prefill.logits.device
            if draft_prefill.logits is not None
            else next(draft_model.parameters()).device
        )
        cache = CacheState.from_prefill(draft_prefill.past_key_values, device)
    return cache


def generate_speculative_events(
    draft_model: PreTrainedModel | None,
    target_model: PreTrainedModel,
    prompt_token_ids: list[int],
    max_tokens: int,
    gamma: int,
    eos_token_ids: int | list[int],
    stop_sequences: list[list[int]] | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    *,
    measure: bool = False,
    regex: str | None = None,
    token_byte_vocabulary: TokenByteVocabulary | None = None,
    json_schema: str | None = None,
    grammar: "CompiledGrammar | None" = None,
) -> Iterator[AcceptedTokenEvent | GenerationFinishedEvent]:
    """Yield accepted tokens and one terminal result from one generation loop.

    At a positive temperature the draft still proposes greedily, and the target
    samples every token itself, so speculation does not change its distribution.
    Drafting ends early if the samples reject too many of its proposals.

    grammar, when given, is regex or json_schema already compiled with
    ``_rust.CompiledGrammar``; it is installed rather than compiled again.
    """
    if isinstance(gamma, bool) or not isinstance(gamma, int) or gamma < 0:
        raise ValueError("gamma must be a nonnegative integer (0 disables speculation)")
    _validate_generation_options(max_tokens, temperature, top_p, seed)
    if gamma == 0:
        # The target-only loop validates the grammar request itself.
        yield from generate_token_events(
            target_model,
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
        return

    grammar_requested = _validate_grammar_request(regex, token_byte_vocabulary, json_schema, grammar)
    if draft_model is None:
        raise ValueError("draft_model is required when speculation is enabled")

    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    stop_sequences = stop_sequences or []
    constraint = None
    grammar_state = None
    grammar_choices = None
    live_grammar_states: set[int] = set()
    generated: list[int] = []
    pending_events: list[int] = []
    event_retain = (
        max(
            (len(sequence) for sequence in stop_sequences if sequence),
            default=1,
        )
        - 1
    )
    finish_reason = "length"
    finished = False
    time_to_first_token = None
    grammar_compile_seconds = None
    mask_times: list[float] | None = [] if measure else None
    proposed_token_count = 0
    accepted_proposal_count = 0
    speculative_iteration_count = 0
    draft_seconds = 0.0
    verify_seconds = 0.0
    # End-to-end timings are always recorded: reading each selected token
    # already synchronizes. Only measure adds the stage synchronizations.
    measurement_device = None
    if measure:
        measurement_device = next(target_model.parameters()).device
        _synchronize_device(measurement_device)
    started_at = time.perf_counter()

    draft_cache = None
    try:
        target_prefill = prefill(target_model, prompt_token_ids)
        device = target_prefill.logits.device
        target_cache = CacheState.from_prefill(
            target_prefill.past_key_values, target_prefill.logits.device
        )
        if grammar_requested:
            compile_started_at = time.perf_counter() if measure else None
            constraint, grammar_state = _initialize_grammar_constraint(
                target_prefill.logits.shape[-1],
                regex,
                token_byte_vocabulary,
                json_schema,
                target_prefill.logits.device,
                grammar,
            )
            if compile_started_at is not None:
                grammar_compile_seconds = time.perf_counter() - compile_started_at
            live_grammar_states.add(grammar_state)
            grammar_choices = _timed_grammar_choices(
                constraint, grammar_state, eos_token_ids, mask_times
            )
            if not grammar_choices:
                finish_reason = "stop"
                finished = True

        sampler = TokenSampler(temperature, top_p, seed, device) if temperature > 0 else None
        # Recovery repairs near ties between the two best greedy scores. A sampled
        # token is a random draw, and rounding hardly moves its odds.
        checkpoint = GreedyCheckpoint(target_model, prompt_token_ids, constraint,
                                      live_grammar_states, eos_token_ids=eos_token_ids,
                                      measure=measure, disabled=sampler is not None)
        if not finished:
            if constraint is None:
                first_token_id = (
                    target_prefill.token_id if sampler is None
                    else sampler.select(target_prefill.logits, 0)
                ).item()
            else:
                forced_first = _forced_token_id(grammar_choices)
                if forced_first is not None:
                    first_token_id = forced_first
                else:
                    first_token_id = _grammar_token(
                        grammar_choices, target_prefill.logits, mask_times, sampler
                    ).item()
                grammar_choices = None
            generated.append(first_token_id)
            pending_events.append(generated[-1])
            time_to_first_token = time.perf_counter() - started_at

            if constraint is not None and generated[-1] not in eos_token_ids:
                previous_state = grammar_state
                grammar_state = _advance_grammar_state(
                    constraint,
                    grammar_state,
                    generated[-1],
                    live_grammar_states,
                )
                _release_grammar_states(constraint, [previous_state], live_grammar_states)
                if constraint.is_match_state(grammar_state):
                    grammar_choices = _timed_grammar_choices(
                        constraint, grammar_state, eos_token_ids, mask_times
                    )
                    if not grammar_choices:
                        finish_reason = "stop"
                        finished = True

            if not finished:
                matched_stop_length = _matched_stop_length(generated, stop_sequences)
                if matched_stop_length:
                    del generated[-matched_stop_length:]
                    del pending_events[-matched_stop_length:]
                    finish_reason = "stop"
                    finished = True
                elif generated[-1] in eos_token_ids:
                    finish_reason = "eos"
                    finished = True

            if not finished:
                for token_id in _take_ready_tokens(pending_events, event_retain):
                    yield AcceptedTokenEvent(token_id)

        # A numerical repair can replace target_cache's underlying KV object;
        # do not retain the obsolete object through the prefill result.
        ngram_index = None
        use_confidence = False
        conf_threshold = None
        eff_max_gamma = gamma
        draft_credit = _SAMPLED_DRAFT_CREDIT
        if not finished and len(generated) + 1 == max_tokens:
            # Only one token remains (max_tokens == 2): skip draft prefill and
            # speculation entirely and decode the final token directly on target.
            del target_prefill
            if constraint is not None and grammar_choices is None:
                grammar_choices = _timed_grammar_choices(
                    constraint, grammar_state, eos_token_ids, mask_times
                )
            if constraint is not None and not grammar_choices:
                finish_reason = "stop"
                finished = True
            else:
                if measurement_device is not None:
                    _synchronize_device(measurement_device)
                    verify_started_at = time.perf_counter()
                    mask_seconds_before = sum(mask_times)
                with torch.inference_mode():
                    final_logits = target_cache.extend(
                        target_model,
                        torch.tensor([[generated[-1]]], device=device),
                    )[:, -1, :]
                if constraint is None:
                    final_token = select_tokens(final_logits, sampler, len(generated)).item()
                else:
                    forced_final = _forced_token_id(grammar_choices)
                    if forced_final is not None:
                        final_token = forced_final
                    else:
                        final_token = _grammar_token(
                            grammar_choices, final_logits, mask_times, sampler, len(generated)
                        ).item()
                    grammar_choices = None
                if measurement_device is not None:
                    _synchronize_device(measurement_device)
                    verify_seconds += max(
                        time.perf_counter()
                        - verify_started_at
                        - (sum(mask_times) - mask_seconds_before),
                        0.0,
                    )
                generated.append(final_token)
                pending_events.append(final_token)
                if constraint is not None and final_token not in eos_token_ids:
                    previous_state = grammar_state
                    grammar_state = _advance_grammar_state(
                        constraint, grammar_state, final_token, live_grammar_states
                    )
                    _release_grammar_states(constraint, [previous_state], live_grammar_states)
                    if constraint.is_match_state(grammar_state):
                        grammar_choices = _timed_grammar_choices(
                            constraint, grammar_state, eos_token_ids, mask_times
                        )
                        if not grammar_choices:
                            finish_reason = "stop"
                            finished = True
                if not finished:
                    matched_stop_length = _matched_stop_length(generated, stop_sequences)
                    if matched_stop_length:
                        del generated[-matched_stop_length:]
                        del pending_events[-matched_stop_length:]
                        finish_reason = "stop"
                        finished = True
                    elif final_token in eos_token_ids:
                        finish_reason = "eos"
                        finished = True
        elif not finished and len(generated) < max_tokens:
            checkpoint.seed(target_cache, target_prefill.logits)
            # The first token needs only the target, so the draft prefill runs
            # after that token's yield point and is skipped when generation ends there.
            draft_cache = _start_draft_cache(draft_model, prompt_token_ids, max_tokens)
            # Generated tokens are consumed by the draft from this length on.
            draft_start_length = draft_cache.length
            is_cuda_draft = getattr(draft_cache.device, "type", None) == "cuda"
            use_confidence = (
                _CONFIDENCE_THRESHOLD is not None
                and gamma >= 2
                and is_cuda_draft
            )
            conf_threshold = _CONFIDENCE_THRESHOLD if use_confidence else None
            eff_max_gamma = (
                max(gamma, _MAX_CONFIDENCE_GAMMA)
                if use_confidence
                else gamma
            )
            if _ENABLE_PROMPT_LOOKUP and is_cuda_draft:
                ngram_index = _NgramIndex([*prompt_token_ids, *generated])
            del target_prefill
        else:
            del target_prefill
        while not finished and len(generated) < max_tokens:
            ready_events = []
            if constraint is not None and grammar_choices is None:
                # Shared by the draft's first proposal and the target's first check.
                grammar_choices = _timed_grammar_choices(
                    constraint, grammar_state, eos_token_ids, mask_times
                )
            speculative_iteration_count += 1
            if measurement_device is not None:
                _synchronize_device(measurement_device)
                draft_started_at = time.perf_counter()
                mask_seconds_before = sum(mask_times)
            states_before_draft = set(live_grammar_states)
            draft_length = draft_cache.length
            proposal = propose_tokens(
                draft_model,
                draft_cache,
                generated,
                gamma,
                max_tokens - len(generated) - 1 if draft_credit > 0 else 0,
                eos_token_ids,
                stop_sequences,
                grammar_constraint=constraint,
                grammar_state=grammar_state,
                live_grammar_states=(live_grammar_states if constraint is not None else None),
                mask_times=mask_times,
                grammar_choices=grammar_choices,
                unconsumed=len(generated) - (draft_cache.length - draft_start_length),
                confidence_threshold=conf_threshold,
                max_gamma=eff_max_gamma,
                ngram_index=ngram_index,
            )
            proposed_token_count += len(proposal.token_ids)
            if measurement_device is not None:
                _synchronize_device(measurement_device)
                draft_seconds += max(
                    time.perf_counter()
                    - draft_started_at
                    - (sum(mask_times) - mask_seconds_before),
                    0.0,
                )
            draft_grammar_states = list(live_grammar_states - states_before_draft)
            if measurement_device is not None:
                _synchronize_device(measurement_device)
                verify_started_at = time.perf_counter()
                mask_seconds_before = sum(mask_times)
            verified, verified_grammar_states = _verify_proposal(
                draft_cache,
                target_model,
                target_cache,
                generated[-1],
                proposal,
                grammar_constraint=constraint,
                grammar_state=grammar_state,
                live_grammar_states=(live_grammar_states if constraint is not None else None),
                mask_times=mask_times,
                checkpoint=checkpoint,
                generated_token_ids=generated,
                eos_token_ids=eos_token_ids,
                grammar_choices=grammar_choices,
                sampler=sampler,
            )
            grammar_choices = None
            accepted_proposal_count += verified.accepted_proposal_count
            if sampler is not None:
                draft_steps = proposal.draft_cache_length_after - draft_length
                draft_credit = min(
                    draft_credit
                    + _ACCEPTED_TOKEN_CREDIT * verified.accepted_proposal_count
                    - draft_steps,
                    _SAMPLED_DRAFT_CREDIT,
                )
            if measurement_device is not None:
                _synchronize_device(measurement_device)
                verify_seconds += max(
                    time.perf_counter()
                    - verify_started_at
                    - (sum(mask_times) - mask_seconds_before),
                    0.0,
                )

            # Verification stops at a complete match that cannot grow, so only
            # the final token can end the grammar. Check it before stop
            # sequences, in the same order as target-only generation.
            grammar_complete = False
            if (constraint is not None
                    and len(verified_grammar_states) == len(verified.token_ids)
                    and constraint.is_match_state(verified_grammar_states[-1])):
                grammar_choices = _timed_grammar_choices(
                    constraint, verified_grammar_states[-1], eos_token_ids, mask_times
                )
                grammar_complete = not grammar_choices
            for position, token_id in enumerate(verified.token_ids):
                generated.append(token_id)
                pending_events.append(token_id)
                if grammar_complete and position == len(verified.token_ids) - 1:
                    finish_reason = "stop"
                    finished = True
                    break

                matched_stop_length = _matched_stop_length(generated, stop_sequences)
                if matched_stop_length:
                    del generated[-matched_stop_length:]
                    del pending_events[-matched_stop_length:]
                    finish_reason = "stop"
                    finished = True
                    break
                if token_id in eos_token_ids:
                    finish_reason = "eos"
                    finished = True
                    break

                ready_events.extend(_take_ready_tokens(pending_events, event_retain))

            if constraint is not None:
                # Once finished, any retained state is released by the final cleanup.
                retained_grammar_state = (
                    verified_grammar_states[-1] if verified_grammar_states else grammar_state
                )
                _release_grammar_states(
                    constraint,
                    [
                        state
                        for state in (grammar_state, *draft_grammar_states, *verified_grammar_states)
                        if state != retained_grammar_state
                    ],
                    live_grammar_states,
                )
                grammar_state = retained_grammar_state

            if ngram_index is not None and not finished:
                ngram_index.extend(verified.token_ids)

            for ready_token_id in ready_events:
                yield AcceptedTokenEvent(ready_token_id)

        # Verification can consume an accepted EOS, a token completing the
        # grammar, or a stop sequence. Return KV through the returned prefix
        # only, its last token still outside KV, as target-only generation does.
        returned_length = len(prompt_token_ids) + max(len(generated) - 1, 0)
        if target_cache.length > returned_length:
            target_cache.crop(returned_length)
        for token_id in _take_ready_tokens(pending_events):
            yield AcceptedTokenEvent(token_id)

        if json_schema is not None and finish_reason != "length":
            _validate_json_result(json_schema, token_byte_vocabulary, generated)
        past_key_values = target_cache.past_key_values
    except _TextStop as stop:
        generated = stop.token_ids
        finish_reason = "stop"
        # Verification may have computed later tokens in this same batch.
        # Return only the consumed prefix, with its last token still outside KV.
        target_cache.crop(len(prompt_token_ids) + len(generated) - 1)
        past_key_values = target_cache.past_key_values
        if json_schema is not None:
            _validate_json_result(json_schema, token_byte_vocabulary, generated)
    finally:
        # A graph draft cache is shared model state; free it for the next generation.
        release = getattr(draft_cache, "release", None)
        if release is not None:
            release()
        if constraint is not None and live_grammar_states:
            constraint.release_states(list(live_grammar_states))

    speculation = SpeculationStats(proposed_token_count, accepted_proposal_count,
                                   speculative_iteration_count, checkpoint.report())
    timings = None
    if time_to_first_token is not None:
        # Cache work after the last token read (such as a recovery snapshot)
        # may still be queued; wait so it is counted.
        _synchronize_device(device)
        total_seconds = time.perf_counter() - started_at
        decode_seconds = total_seconds - time_to_first_token
        decode_token_count = max(len(generated) - 1, 0)
        timings = GenerationTimings(
            time_to_first_token_seconds=time_to_first_token,
            decode_tokens_per_second=(
                decode_token_count / decode_seconds
                if decode_token_count and decode_seconds > 0
                else None
            ),
            total_seconds=total_seconds,
            grammar_compile_seconds=grammar_compile_seconds,
            proposed_token_count=proposed_token_count,
            accepted_proposal_count=accepted_proposal_count,
            # With no proposals there is no rate, as for target-only runs.
            acceptance_rate=(
                accepted_proposal_count / proposed_token_count if proposed_token_count else None
            ),
            speculative_iteration_count=speculative_iteration_count,
            draft_seconds=draft_seconds if measure else None,
            verify_seconds=verify_seconds if measure else None,
            mask_seconds=sum(mask_times) if measure else None,
            verification_replays=checkpoint.replays,
            canonical_replay_tokens=checkpoint.replayed_tokens,
            replay_stats=speculation.replay_stats,
        )
    yield GenerationFinishedEvent(
        GenerationResult(generated, past_key_values, finish_reason, timings, speculation)
    )


def generate_speculative(
    draft_model: PreTrainedModel | None,
    target_model: PreTrainedModel,
    prompt_token_ids: list[int],
    max_tokens: int,
    gamma: int,
    eos_token_ids: int | list[int],
    stop_sequences: list[list[int]] | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    *,
    measure: bool = False,
    regex: str | None = None,
    token_byte_vocabulary: TokenByteVocabulary | None = None,
    json_schema: str | None = None,
    grammar: "CompiledGrammar | None" = None,
) -> GenerationResult:
    """Collect the shared event stream into the established result shape."""
    accepted_token_ids = []
    events = generate_speculative_events(
        draft_model,
        target_model,
        prompt_token_ids,
        max_tokens,
        gamma,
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
            if isinstance(event, AcceptedTokenEvent):
                accepted_token_ids.append(event.token_id)
                continue
            if accepted_token_ids != event.result.token_ids:
                raise RuntimeError("Accepted-token events do not match the final result")
            return event.result
        raise RuntimeError("Generation ended without a terminal event")
    finally:
        events.close()


def _finish_text_stop(event_iterator, token_ids: list[int]) -> GenerationFinishedEvent:
    """Finalize native generators; foreign iterators have no cache or timings."""
    signal = _TextStop(token_ids)
    throw = getattr(event_iterator, "throw", None)
    if throw is not None:
        try:
            terminal = throw(signal)
        except _TextStop as escaped:
            if escaped is not signal:
                raise
        else:
            if (not isinstance(terminal, GenerationFinishedEvent)
                    or terminal.result.token_ids != token_ids
                    or terminal.result.finish_reason != "stop"):
                raise RuntimeError("Generation did not finalize at the decoded text stop")
            return terminal
    return GenerationFinishedEvent(GenerationResult(list(token_ids), None, "stop"))


def decode_speculative_events(
    events: Iterable[AcceptedTokenEvent | GenerationFinishedEvent],
    tokenizer,
    stop: list[str] | None = None,
) -> Iterator[TextDeltaEvent | GenerationFinishedEvent]:
    """Decode events, stopping the producer as soon as a text stop is detected.

    Native producers retain cache and timing metadata when stopped. For a plain
    iterable, the early terminal result has only the consumed token IDs; cache
    and timings are unavailable. Stop-containing tokens remain in this prefix.
    """
    token_ids: list[int] = []
    decoded = ""
    emitted = ""
    pending = ""
    terminal_seen = False
    source_closed = False
    event_iterator = iter(events)
    try:
        for event in event_iterator:
            if terminal_seen:
                raise RuntimeError("Generation emitted events after completion")
            if isinstance(event, AcceptedTokenEvent):
                token_ids.append(event.token_id)
                current = tokenizer.decode(token_ids, skip_special_tokens=True)
                stable = current.rstrip("\ufffd")
                if not stable.startswith(decoded):
                    raise RuntimeError("Tokenizer changed already-decoded text")
                pending += stable[len(decoded) :]
                decoded = stable
                text, pending, stopped = _flush_stream_text(pending, stop)
                if stopped:
                    terminal = _finish_text_stop(event_iterator, token_ids)
                    close = getattr(event_iterator, "close", None)
                    source_closed = True
                    if close is not None:
                        close()
                    if text:
                        yield TextDeltaEvent(text)
                    yield terminal
                    return
                if text:
                    emitted += text
                    yield TextDeltaEvent(text)
                continue

            terminal_seen = True
            final_text = tokenizer.decode(event.result.token_ids, skip_special_tokens=True)
            positions = [final_text.find(sequence) for sequence in (stop or []) if sequence]
            positions = [position for position in positions if position >= 0]
            if positions:
                final_text = final_text[: min(positions)]
                event = GenerationFinishedEvent(event.result._replace(finish_reason="stop"))
            if not final_text.startswith(emitted):
                raise RuntimeError("Streamed text does not match the final result")
            remaining = final_text[len(emitted) :]
            if remaining:
                yield TextDeltaEvent(remaining)
            yield event

        if not terminal_seen:
            raise RuntimeError("Generation ended without a terminal event")
    finally:
        close = getattr(event_iterator, "close", None)
        if close is not None and not source_closed:
            close()
