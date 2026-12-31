"""Canonical cache replay for ambiguous low-precision greedy verification."""

import time

import torch

from onyx_cuda.cache import CacheState, snapshot_cache
from onyx_cuda.generation import _grammar_choices
from onyx_cuda.masking import TokenMask, grammar_argmax
from onyx_cuda.prefill import prefill


def select_and_check_unconstrained(logits: torch.Tensor) -> tuple[list[int], list[bool]]:
    """Select greedy tokens and flag rounding ambiguity in one topk(2) + one sync.

    When a position has an exact tie, topk(2) guarantees gap == 0 <= tolerance,
    so ambiguity is always flagged before tie-breaking can affect output.
    """
    if logits.shape[-1] < 2 or logits.dtype not in (torch.float16, torch.bfloat16):
        tokens = logits[0].argmax(dim=-1).tolist()
        return tokens, [False] * len(tokens)
    top2 = logits[0].topk(2, dim=-1)
    values = top2.values.float()
    tolerance = torch.finfo(logits.dtype).eps * values.abs().amax(-1).clamp_min(1)
    ambiguous = values[:, 0] - values[:, 1] <= tolerance
    tokens, flags = torch.stack((top2.indices[:, 0], ambiguous.to(torch.long))).tolist()
    return tokens, [bool(flag) for flag in flags]


def mask_rows(logits: torch.Tensor, masks) -> torch.Tensor:
    """Apply one TokenMask to each verified position, in order."""
    blocked = torch.stack([mask.blocked for mask in masks])
    return logits[0, : len(masks)].masked_fill(blocked, -torch.inf)


def select_and_check_masked(
    logits: torch.Tensor, masks, *, check_ambiguity: bool
) -> tuple[list[int], list[bool]]:
    """Apply TokenMasks, select greedy tokens, and check ambiguity in one sync."""
    count = len(masks)
    if count == 0:
        return [], []
    masked = mask_rows(logits, masks)
    has_ambiguous_candidate = (
        check_ambiguity
        and logits.dtype in (torch.float16, torch.bfloat16)
        and logits.shape[-1] >= 2
        and any(len(mask) >= 2 for mask in masks)
    )
    if has_ambiguous_candidate:
        top2 = masked.topk(2, dim=-1)
        values = top2.values.float()
        tolerance = torch.finfo(logits.dtype).eps * values.abs().amax(-1).clamp_min(1)
        ambiguous = values[:, 0] - values[:, 1] <= tolerance
        tokens, flags = torch.stack((top2.indices[:, 0], ambiguous.to(torch.long))).tolist()
        return tokens, [bool(flags[i]) and len(masks[i]) >= 2 for i in range(count)]
    return masked.argmax(dim=-1).tolist(), [False] * count


def ambiguous_logits(logits, token_count, choices=None):
    """Check the rounding scale of the two strongest eligible token scores.

    choices lists the token IDs selectable at each position; None allows all.
    This is a numerical guard, not a proof of an error bound through every
    transformer layer. Exact output comparison remains a required release gate.
    """
    if logits.dtype not in (torch.float16, torch.bfloat16):
        return False
    if choices is None:
        values = logits[0, :token_count].topk(2).values.float()
        tolerance = torch.finfo(logits.dtype).eps * values.abs().amax(-1).clamp_min(1)
        return bool(torch.any(values[:, 0] - values[:, 1] <= tolerance).item())
    choices = choices[:token_count]
    if choices and all(isinstance(valid, TokenMask) for valid in choices):
        # One synchronization for all positions. With two or more eligible
        # tokens, the top two of the masked row are the eligible top two.
        rows = [position for position, valid in enumerate(choices) if len(valid) >= 2]
        if not rows:
            return False
        blocked = torch.stack([choices[position].blocked for position in rows])
        values = logits[0, rows].masked_fill(blocked, -torch.inf).topk(2).values.float()
        tolerance = torch.finfo(logits.dtype).eps * values.abs().amax(-1).clamp_min(1)
        return bool(torch.any(values[:, 0] - values[:, 1] <= tolerance).item())
    for position, valid in enumerate(choices):
        if len(valid) < 2:
            continue
        eligible = logits[0, position].index_select(
            0, torch.tensor(valid, device=logits.device, dtype=torch.long))
        values = eligible.topk(2).values.float()
        tolerance = torch.finfo(logits.dtype).eps * values.abs().max().clamp_min(1)
        if (values[0] - values[1] <= tolerance).item():
            return True
    return False


class GreedyCheckpoint:
    """Retain clean scalar-decoded checkpoints independently of speculative KV.

    Catch-up checks previously emitted tokens rather than silently accepting a
    changed prefix. The checkpoint advances monotonically across recovery runs.
    Its grammar handles share the generation loop's final cleanup registry.
    """

    def __init__(self, model, prompt_ids, constraint, live_states, *,
                 eos_token_ids=(), measure=False, disabled=False):
        self.model = model
        self.prompt_ids = prompt_ids
        self.constraint = constraint
        self.live_states = live_states
        self.eos_token_ids = eos_token_ids
        self.cache = None
        self.logits = None
        self.state = None
        self.replays = 0
        self.replayed_tokens = 0
        self.target_is_canonical = True
        self.measure = measure
        self.profile = {name: 0.0 for name in (
            "snapshot_seconds", "prefill_seconds", "history_seconds", "proposal_seconds")}
        self.history_tokens = 0
        self.proposal_tokens = 0
        self.skipped_proposal_tokens = 0
        self.chunked_history_tokens = 0
        self.graph_replay_fallbacks = 0
        self.disabled = disabled or bool(getattr(model, "_onyx_replay_disabled", False))
        self.replay_backend = None if self.disabled else getattr(model, "_onyx_replay_backend", None)

    def _start(self):
        if not self.measure:
            return None
        device = next(self.model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def _finish(self, name, started):
        if started is not None:
            device = next(self.model.parameters()).device
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            self.profile[name] += time.perf_counter() - started

    def seed(self, cache, logits):
        """Preserve the already computed clean prompt before any speculation."""
        if self.disabled:
            return
        started = self._start()
        self.cache = snapshot_cache(cache)
        self.logits = logits.clone()
        if self.constraint is not None:
            self.state = self.constraint.init_state()
            self.live_states.add(self.state)
        self._finish("snapshot_seconds", started)

    def before_forward(self, batch):
        # A one-token step is scalar decoding and keeps the target canonical.
        # With fixed gamma it happens only for the final token, so no batched
        # forward follows it and the checkpoint never needs to adopt its KV.
        if self.disabled:
            return
        if batch.shape[1] > 1:
            self.target_is_canonical = False

    def _select(self):
        if self.constraint is None:
            return self.logits.argmax(-1).item()
        choices = _grammar_choices(self.constraint, self.state, self.eos_token_ids)
        return grammar_argmax(self.logits, choices).item()

    def _advance_state(self, token):
        # EOS ends generation and has no grammar bytes to consume.
        if self.constraint is not None and token not in self.eos_token_ids:
            previous = self.state
            self.state = self.constraint.advance_state(previous, token)
            self.live_states.add(self.state)
            self.constraint.release_states([previous])
            self.live_states.remove(previous)

    def replay(self, target_cache, batch, generated, *, confirmed_prefix: int = 0):
        if self.cache is None:
            started = self._start()
            initial = prefill(self.model, self.prompt_ids)
            self.cache = CacheState.from_prefill(initial.past_key_values, initial.logits.device)
            self.logits = initial.logits
            if self.constraint is not None:
                self.state = self.constraint.init_state()
                self.live_states.add(self.state)
            self._finish("prefill_seconds", started)
        consumed = self.cache.length - len(self.prompt_ids)
        if not 0 <= consumed <= len(generated) - 1:
            raise RuntimeError("Canonical cache is not a prefix of generated tokens")
        with torch.inference_mode():
            started = self._start()
            if self.replay_backend is not None and hasattr(self.cache, "has_unmodified_all_ones_mask"):
                mask_verified = (
                    self.cache.has_unmodified_all_ones_mask()
                    or bool(torch.all(self.cache.attention_mask == 1).item())
                )
            else:
                mask_verified = False
            while consumed < len(generated) - 1:
                token = generated[consumed]
                if self._select() != token:
                    raise RuntimeError("Greedy numerical replay found a noncanonical emitted prefix")
                remaining = len(generated) - 1 - consumed
                widths = getattr(self.replay_backend, "widths", (2, 3, 8))
                width = max((w for w in widths if w <= remaining), default=1)
                if self.replay_backend is not None and width > 1:
                    # Commit only a checked chunk. A numerical mismatch leaves
                    # the clean checkpoint and grammar state intact for scalar recovery.
                    ids = torch.tensor([generated[consumed:consumed + width]], device=batch.device)
                    expected = generated[consumed + 1:consumed + width + 1]
                    exact_last = consumed + width == len(generated) - 1
                    trial_states: list[int] = []
                    chunk_choices = None
                    try:
                        if self.constraint is not None:
                            chunk_choices = []
                            state = self.state
                            for step_token in generated[consumed:consumed + width]:
                                if step_token not in self.eos_token_ids:
                                    state = self.constraint.advance_state(state, step_token)
                                    self.live_states.add(state)
                                    trial_states.append(state)
                                step_choices = _grammar_choices(
                                    self.constraint, state, self.eos_token_ids
                                )
                                if not step_choices:
                                    chunk_choices = None
                                    break
                                chunk_choices.append(step_choices)
                        matched = False
                        last_logits = None
                        trial = None
                        if self.constraint is None or chunk_choices is not None:
                            if hasattr(self.replay_backend, "extend_verified"):
                                matched, last_logits = self.replay_backend.extend_verified(
                                    self.cache,
                                    ids,
                                    expected_tokens=expected,
                                    exact_last=exact_last,
                                    expected_choices=chunk_choices,
                                    mask_verified=mask_verified,
                                )
                            else:
                                trial = snapshot_cache(self.cache)
                                if getattr(self.replay_backend, "supports_expected_tokens", False):
                                    chunk = self.replay_backend.extend(
                                        trial, ids, expected_tokens=expected,
                                        exact_last=exact_last,
                                    )
                                else:
                                    chunk = self.replay_backend.extend(trial, ids)
                                if chunk is not None:
                                    if chunk_choices is None:
                                        selected = chunk.argmax(-1).flatten().tolist()
                                    elif all(
                                        isinstance(c, TokenMask) and c.blocked.shape[-1] == chunk.shape[-1]
                                        for c in chunk_choices
                                    ):
                                        blocked = torch.stack([c.blocked for c in chunk_choices])
                                        selected = (
                                            chunk[0]
                                            .masked_fill(blocked, -torch.inf)
                                            .argmax(-1)
                                            .tolist()
                                        )
                                    else:
                                        selected = [
                                            grammar_argmax(chunk[:, j, :], chunk_choices[j]).item()
                                            for j in range(width)
                                        ]
                                    if selected == expected:
                                        matched = True
                                        last_logits = chunk[:, -1, :].clone()
                                del chunk
                        if matched:
                            if trial is not None:
                                self.cache = trial
                            self.logits = last_logits
                            if trial_states:
                                old_states = [self.state, *trial_states[:-1]]
                                self.state = trial_states[-1]
                                trial_states.clear()
                                self.constraint.release_states(old_states)
                                self.live_states.difference_update(old_states)
                            self.replayed_tokens += width
                            self.history_tokens += width
                            self.chunked_history_tokens += width
                            consumed += width
                            del trial, last_logits
                            continue
                    finally:
                        if trial_states:
                            self.constraint.release_states(trial_states)
                            self.live_states.difference_update(trial_states)
                    self.graph_replay_fallbacks += 1
                    self.replay_backend = None
                self.logits = self.cache.extend(self.model, torch.tensor(
                    [[token]], device=batch.device))[:, -1, :]
                self._advance_state(token)
                self.replayed_tokens += 1
                self.history_tokens += 1
                consumed += 1
            if self._select() != generated[-1]:
                raise RuntimeError("Greedy numerical replay found a noncanonical current token")
            self._finish("history_seconds", started)
            started = self._start()
            rows = []
            state = self.state
            owned_state = None
            batch_width = batch.shape[1]
            confirmed_limit = max(0, min(confirmed_prefix, batch_width))
            try:
                i = 0
                while i < batch_width:
                    chunk_rows = None
                    cache_len_before = self.cache.length
                    if self.replay_backend is not None and i < confirmed_limit:
                        widths = getattr(self.replay_backend, "widths", (2, 3, 8))
                        rem_conf = confirmed_limit - i
                        chunk_w = max((w for w in widths if w <= rem_conf), default=1)
                        if chunk_w > 1:
                            chunk_rows = self.replay_backend.extend(
                                self.cache, batch[:, i:i + chunk_w]
                            )
                    if chunk_rows is not None:
                        step_count = chunk_rows.shape[1]
                    else:
                        chunk_rows = self.cache.extend(self.model, batch[:, i:i + 1])
                        step_count = 1
                    stopped_early = False
                    for j in range(step_count):
                        pos = i + j
                        row = chunk_rows[:, j:j + 1, :]
                        rows.append(row)
                        # The verifier accepts at most through EOS; later logits are unused.
                        if batch[0, pos].item() in self.eos_token_ids:
                            stopped_early = True
                            if j + 1 < step_count:
                                self.cache.crop(cache_len_before + j + 1)
                            break
                        if self.constraint is not None:
                            next_state = self.constraint.advance_state(state, batch[0, pos].item())
                            self.live_states.add(next_state)
                            if owned_state is not None:
                                self.constraint.release_states([owned_state])
                                self.live_states.remove(owned_state)
                            state = owned_state = next_state
                            # The verifier stops when a proposed token completes a
                            # match that cannot grow; no following logits are used.
                            choices = _grammar_choices(self.constraint, state, self.eos_token_ids)
                            if not choices:
                                stopped_early = True
                                if j + 1 < step_count:
                                    self.cache.crop(cache_len_before + j + 1)
                                break
                            token = grammar_argmax(row[:, -1, :], choices).item()
                        else:
                            token = row[:, -1, :].argmax(-1).item()
                        if pos + 1 < batch_width and token != batch[0, pos + 1].item():
                            stopped_early = True
                            if j + 1 < step_count:
                                self.cache.crop(cache_len_before + j + 1)
                            break
                    if stopped_early:
                        break
                    i += step_count
            finally:
                if owned_state is not None:
                    self.constraint.release_states([owned_state])
                    self.live_states.remove(owned_state)
            logits = torch.cat(rows, dim=1)
            self._finish("proposal_seconds", started)
        self.replayed_tokens += len(rows)
        self.proposal_tokens += len(rows)
        self.skipped_proposal_tokens += batch.shape[1] - len(rows)
        self.replays += 1
        target_cache.past_key_values = self.cache.past_key_values
        target_cache.attention_mask = self.cache.attention_mask
        target_cache.cache_position = self.cache.cache_position
        if hasattr(target_cache, "_sync_all_ones_mask_from"):
            target_cache._sync_all_ones_mask_from(self.cache)
        return logits

    def commit(self, target_cache, batch, accepted, logits):
        # Clone after rollback; the next speculative extension must not mutate
        # this canonical checkpoint. Keep only the next-position logits.
        started = self._start()
        self.cache = snapshot_cache(target_cache)
        self.logits = logits[:, accepted, :].clone()
        self.target_is_canonical = True
        for token in batch[0, :accepted + 1].tolist():
            self._advance_state(token)
        self._finish("snapshot_seconds", started)

    def report(self):
        return {"verification_replays": self.replays,
                "canonical_replay_tokens": self.replayed_tokens,
                "history_replay_tokens": self.history_tokens,
                "proposal_replay_tokens": self.proposal_tokens,
                "skipped_proposal_tokens": self.skipped_proposal_tokens,
                "chunked_history_tokens": self.chunked_history_tokens,
                "graph_replay_fallbacks": self.graph_replay_fallbacks,
                "stage_seconds": dict(self.profile) if self.measure else None}
