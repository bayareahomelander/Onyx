import json
import re
from types import SimpleNamespace

import pytest
import torch

import onyx_cuda.speculative as speculative_module
from onyx_cuda.benchmark_corpus import SMOKE_MAX_TOKENS as MAX_TOKENS, SMOKE_PROMPTS as PROMPTS
from onyx_cuda.cache import CacheState
from onyx_cuda.generation import GenerationResult, generate_tokens
from onyx_cuda.model import load_model_pair
from onyx_cuda.prefill import prefill
from onyx_cuda.prompt import format_prompt
from onyx_cuda.speculative import (
    AcceptedTokenEvent,
    GenerationFinishedEvent,
    ProposalResult,
    TextDeltaEvent,
    VerificationResult,
    decode_speculative_events,
    generate_speculative,
    generate_speculative_events,
    propose_tokens,
    verify_proposal,
)
from onyx_cuda.vocabulary import (
    TokenByteVocabulary,
    build_token_byte_vocabulary,
)


class ScriptedCache:
    device = torch.device("cpu")
    def __init__(self, token_ids):
        self.token_ids = iter(token_ids)
        self.inputs = []
        self.widths = []
        self.length = 4
        self.attention_mask = torch.ones((1, 4), dtype=torch.long)
        self.past_key_values = self

    def extend(self, model, input_ids):
        self.inputs.extend(input_ids.flatten().tolist())
        self.widths.append(input_ids.shape[1])
        self.length += input_ids.shape[1]
        logits = torch.full((1, input_ids.shape[1], 16), -1.0)
        for position in range(input_ids.shape[1]):
            logits[0, position, next(self.token_ids)] = 0
        return logits

    def crop(self, length):
        self.length = length


def test_propose_tokens_extend_token_stops_immediately_on_eos_and_stop():
    class ExtendTokenCache:
        device = torch.device("cpu")

        def __init__(self, tokens):
            self._tokens = iter(tokens)
            self.length = 4
            self.calls = []
            self.crops = []

        def extend_token(self, model, input_ids):
            self.calls.append(input_ids.flatten().tolist())
            self.length += input_ids.shape[1]
            return torch.tensor([next(self._tokens)], dtype=torch.long)

        def crop(self, length):
            self.crops.append(length)
            self.length = length

    # EOS on the first draft step must not execute remaining gamma steps.
    eos_cache = ExtendTokenCache([99, 7, 8])
    proposal = propose_tokens(None, eos_cache, [1], gamma=3, remaining_tokens=10, eos_token_ids=99)
    assert proposal.token_ids == [99]
    assert eos_cache.calls == [[1]]
    assert eos_cache.crops == []
    assert proposal.draft_cache_length_after == 5

    # Stop sequence on the second draft step must stop before the third step.
    stop_cache = ExtendTokenCache([2, 3, 4])
    proposal = propose_tokens(
        None, stop_cache, [1], gamma=3, remaining_tokens=10, eos_token_ids=99, stop_sequences=[[2, 3]]
    )
    assert proposal.token_ids == [2, 3]
    assert stop_cache.calls == [[1], [2]]
    assert stop_cache.crops == []
    assert proposal.draft_cache_length_after == 6


class TrackingGrammar:
    def __init__(self, valid_tokens, matching_histories):
        self.valid_tokens = valid_tokens
        self.matching_histories = set(matching_histories)
        self.states = {}
        self.next_state = 1
        self.advance_calls = []

    @property
    def active_states(self):
        return set(self.states)

    def init_state(self):
        state = self.next_state
        self.next_state += 1
        self.states[state] = ()
        return state

    def get_valid_token_ids(self, state):
        return self.valid_tokens.get(self.states[state], [])

    def advance_state(self, state, token_id):
        history = self.states[state]
        self.advance_calls.append((history, token_id))
        next_state = self.next_state
        self.next_state += 1
        self.states[next_state] = (*history, token_id)
        return next_state

    def is_match_state(self, state):
        return self.states[state] in self.matching_histories

    def release_states(self, states):
        for state in states:
            if state not in self.states:
                raise ValueError(f"unknown grammar state {state}")
        for state in states:
            del self.states[state]


def _cpu_grammar_mask(logits, valid_token_ids):
    masked = torch.full_like(logits, -torch.inf)
    masked[..., valid_token_ids] = logits[..., valid_token_ids]
    return masked


def _run_scripted_constrained_speculation(
    monkeypatch,
    grammar,
    *,
    draft_tokens,
    target_tokens,
    max_tokens=3,
    regex="pattern",
    json_schema=None,
    vocabulary=None,
    events=False,
    collect=True,
):
    draft_model = object()
    target_model = object()
    draft_cache = ScriptedCache(draft_tokens)
    target_cache = ScriptedCache(target_tokens)

    def scripted_prefill(model, prompt_token_ids):
        cache = draft_cache if model is draft_model else target_cache
        logits = torch.full((1, 16), -1.0)
        logits[0, 1] = 0
        return SimpleNamespace(
            logits=logits,
            past_key_values=cache,
            token_id=torch.tensor([1]),
        )

    monkeypatch.setattr(speculative_module, "prefill", scripted_prefill)
    monkeypatch.setattr(
        speculative_module.CacheState,
        "from_prefill",
        classmethod(lambda cls, cache, device: cache),
    )
    monkeypatch.setattr(
        speculative_module,
        "_initialize_grammar_constraint",
        lambda *args: (grammar, grammar.init_state()),
    )
    monkeypatch.setattr(
        speculative_module, "grammar_argmax",
        lambda scores, valid, **_: _cpu_grammar_mask(scores, valid).argmax(dim=-1),
    )
    vocabulary = vocabulary or TokenByteVocabulary([b""] * 16, 0, 16)
    generate = generate_speculative_events if events else generate_speculative
    result = generate(
        draft_model,
        target_model,
        [0],
        max_tokens=max_tokens,
        gamma=4,
        eos_token_ids=15,
        regex=None if json_schema is not None else regex,
        token_byte_vocabulary=vocabulary,
        json_schema=json_schema,
    )
    if events and collect:
        result = list(result)
    return result, draft_cache, target_cache


def _run_scripted_speculation(
    monkeypatch,
    *,
    first_token,
    draft_tokens,
    target_tokens,
    max_tokens,
    gamma=4,
    eos=15,
    stops=None,
    measure=False,
    events=False,
):
    draft_model = torch.nn.Linear(1, 1) if measure else object()
    target_model = torch.nn.Linear(1, 1) if measure else object()
    draft_cache = ScriptedCache(draft_tokens)
    target_cache = ScriptedCache(target_tokens)

    def scripted_prefill(model, prompt_token_ids):
        cache = draft_cache if model is draft_model else target_cache
        return SimpleNamespace(
            logits=torch.zeros((1, 16)),
            past_key_values=cache,
            token_id=torch.tensor([first_token]),
        )

    monkeypatch.setattr(speculative_module, "prefill", scripted_prefill)
    monkeypatch.setattr(
        speculative_module.CacheState,
        "from_prefill",
        classmethod(lambda cls, cache, device: cache),
    )
    generate = generate_speculative_events if events else generate_speculative
    result = generate(
        draft_model,
        target_model,
        [0],
        max_tokens=max_tokens,
        gamma=gamma,
        eos_token_ids=eos,
        stop_sequences=stops,
        measure=measure,
    )
    if events:
        result = list(result)
    return result, draft_cache, target_cache


def _result_from_events(events, tokenizer, stop=None):
    events = list(events)
    accepted = [event.token_id for event in events if isinstance(event, AcceptedTokenEvent)]
    decoded = list(decode_speculative_events(events, tokenizer, stop=stop))
    text = "".join(event.text for event in decoded if isinstance(event, TextDeltaEvent))
    finished = [event for event in decoded if isinstance(event, GenerationFinishedEvent)]
    assert len(finished) == 1
    result = finished[0].result
    assert accepted == result.token_ids
    expected = tokenizer.decode(result.token_ids, skip_special_tokens=True)
    if stop:
        positions = [expected.find(sequence) for sequence in stop if sequence]
        positions = [position for position in positions if position >= 0]
        if positions:
            expected = expected[: min(positions)]
    assert text == expected
    return result, text


class _MappedTokenizer:
    def __init__(self, decoded):
        self.decoded = decoded

    def decode(self, token_ids, skip_special_tokens=False):
        assert skip_special_tokens is True
        key = tuple(token_ids)
        if key in self.decoded:
            return self.decoded[key]
        return "".join(self.decoded[token] for token in token_ids)


def test_speculative_options_fail_before_prefill(monkeypatch):
    monkeypatch.setattr(
        speculative_module,
        "prefill",
        lambda *args: pytest.fail("prefill must not run"),
    )

    with pytest.raises(ValueError, match="gamma"):
        generate_speculative(object(), object(), [0], 1, -1, [])
    with pytest.raises(ValueError, match="max_tokens"):
        generate_speculative(object(), object(), [0], 0, 1, [])
    with pytest.raises(ValueError, match="token_byte_vocabulary"):
        generate_speculative(object(), object(), [0], 1, 1, [], regex="CUDA")


def test_constrained_rejection_verifies_from_canonical_state_and_releases(
    monkeypatch,
):
    grammar = TrackingGrammar(
        {(): [1], (1,): [2, 3]},
        {(1, 3)},
    )
    result, _, _ = _run_scripted_constrained_speculation(
        monkeypatch,
        grammar,
        draft_tokens=[2],
        target_tokens=[3, 0],
    )

    assert (result.token_ids, result.finish_reason) == ([1, 3], "stop")
    assert ((1,), 2) in grammar.advance_calls
    assert ((1,), 3) in grammar.advance_calls
    assert ((1, 2), 3) not in grammar.advance_calls
    assert not grammar.active_states


def test_constrained_event_stream_matches_result_and_releases_states(
    monkeypatch,
):
    grammar = TrackingGrammar(
        {(): [1], (1,): [2, 3]},
        {(1, 3)},
    )
    events, _, _ = _run_scripted_constrained_speculation(
        monkeypatch,
        grammar,
        draft_tokens=[2],
        target_tokens=[3, 0],
        events=True,
    )

    result, text = _result_from_events(events, _MappedTokenizer({1: "A", 3: "B"}))
    assert result.token_ids == [1, 3]
    assert result.finish_reason == "stop"
    assert text == "AB"
    assert not grammar.active_states


def test_constrained_draft_masks_invalid_token_and_validates_json(monkeypatch):
    grammar = TrackingGrammar(
        {(): [1], (1,): [2]},
        {(1, 2)},
    )
    token_bytes = [b""] * 16
    token_bytes[1] = b"{"
    token_bytes[2] = b"}"
    vocabulary = TokenByteVocabulary(token_bytes, 0, 14)
    result, _, _ = _run_scripted_constrained_speculation(
        monkeypatch,
        grammar,
        draft_tokens=[7, 0],
        target_tokens=[2, 9],
        json_schema='{"type":"object"}',
        vocabulary=vocabulary,
    )

    assert result.token_ids == [1, 2]
    assert result.finish_reason == "stop"
    assert grammar.advance_calls.count(((1,), 2)) == 1
    assert all(token_id != 7 for _, token_id in grammar.advance_calls)
    assert not grammar.active_states


def test_verifier_prefetches_the_draft_final_state_before_scanning_it(monkeypatch):
    class PrefetchingGrammar(TrackingGrammar):
        def __init__(self):
            super().__init__({}, set())
            self.events = []

        def get_valid_token_ids(self, state):
            self.events.append(("scan", self.states[state]))
            return [1, 2, 3, 4]

        def prefetch(self, state):
            self.events.append(("prefetch", self.states[state]))

    grammar = PrefetchingGrammar()
    result, _, _ = _run_scripted_constrained_speculation(
        monkeypatch, grammar, draft_tokens=[2, 3, 0], target_tokens=[2, 3, 4], max_tokens=4,
    )

    assert result.token_ids == [1, 2, 3, 4]
    prefetched = grammar.events.index(("prefetch", (1, 2, 3)))
    assert ("scan", (1, 2, 3)) not in grammar.events[:prefetched]
    assert ("scan", (1, 2, 3)) in grammar.events[prefetched:]
    assert not grammar.active_states


def test_constrained_error_releases_every_state(monkeypatch):
    grammar = TrackingGrammar({(): [1], (1,): []}, set())

    with pytest.raises(ValueError, match="no valid token continuation"):
        _run_scripted_constrained_speculation(
            monkeypatch,
            grammar,
            draft_tokens=[2],
            target_tokens=[2],
        )

    assert not grammar.active_states


def test_closing_event_iterator_releases_grammar(monkeypatch):
    grammar = TrackingGrammar(
        {(): [1], (1,): [2, 3]},
        {(1, 3)},
    )
    events, _, _ = _run_scripted_constrained_speculation(
        monkeypatch,
        grammar,
        draft_tokens=[2],
        target_tokens=[3, 0],
        events=True,
        collect=False,
    )

    try:
        event = next(events)
        assert isinstance(event, AcceptedTokenEvent)
        assert event.token_id == 1
        assert grammar.active_states
    finally:
        events.close()

    assert not grammar.active_states


def test_gamma_zero_forwards_sampling_and_grammar_to_the_target_loop(monkeypatch):
    vocabulary = TokenByteVocabulary([b"x"], 0, 0)
    expected = GenerationResult([0], object(), "length")
    captured = {}

    def fake_generate_tokens(*args, **kwargs):
        captured.update(kwargs)
        yield AcceptedTokenEvent(0)
        yield GenerationFinishedEvent(expected)

    monkeypatch.setattr(speculative_module, "generate_token_events", fake_generate_tokens)
    result = generate_speculative(
        object(),
        object(),
        [0],
        max_tokens=1,
        gamma=0,
        eos_token_ids=[],
        temperature=0.8,
        regex=None,
        token_byte_vocabulary=vocabulary,
        json_schema='{"type":"string"}',
    )

    assert result is expected
    assert captured["regex"] is None
    assert captured["token_byte_vocabulary"] is vocabulary
    assert captured["json_schema"] == '{"type":"string"}'
    assert captured["temperature"] == 0.8
    assert captured["measure"] is False

    captured.clear()
    events = list(
        generate_speculative_events(
            object(),
            object(),
            [0],
            max_tokens=1,
            gamma=0,
            eos_token_ids=[],
            temperature=0.8,
            regex=None,
            token_byte_vocabulary=vocabulary,
            json_schema='{"type":"string"}',
        )
    )
    replayed, text = _result_from_events(events, _MappedTokenizer({0: "x"}))
    assert captured["regex"] is None
    assert captured["json_schema"] == '{"type":"string"}'
    assert replayed is expected
    assert [event.token_id for event in events if isinstance(event, AcceptedTokenEvent)] == [0]
    assert text == "x"


def test_speculative_metrics_count_proposals_and_stages(monkeypatch):
    result, _, _ = _run_scripted_speculation(
        monkeypatch,
        first_token=1,
        draft_tokens=[2, 3, 0],
        target_tokens=[2, 4, 9, 5],
        max_tokens=4,
        gamma=2,
        measure=True,
    )

    assert result.token_ids == [1, 2, 4, 5]
    assert result.finish_reason == "length"
    assert result.timings is not None
    assert result.timings.proposed_token_count == 2
    assert result.timings.accepted_proposal_count == 1
    assert result.timings.acceptance_rate == 0.5
    assert result.timings.speculative_iteration_count == 2
    assert result.timings.draft_seconds >= 0
    assert result.timings.verify_seconds >= 0
    assert result.timings.mask_seconds == 0
    assert result.timings.total_seconds >= (result.timings.time_to_first_token_seconds)


def test_full_acceptance_folds_the_draft_catch_up_into_the_next_step(monkeypatch):
    # Round 1 accepts [2, 3] and adds 4; round 2 starts by consuming 3 and 4 in
    # one two-token draft step (row 9 unused). The final round adds no step.
    result, draft_cache, _ = _run_scripted_speculation(
        monkeypatch,
        first_token=1,
        draft_tokens=[2, 3, 9, 5, 6],
        target_tokens=[2, 3, 4, 5, 6, 7],
        max_tokens=7,
        gamma=2,
    )

    assert (result.token_ids, result.finish_reason) == ([1, 2, 3, 4, 5, 6, 7], "length")
    assert draft_cache.widths == [1, 1, 2, 1]
    assert draft_cache.inputs == [1, 2, 3, 4, 5]
    assert result.speculation[:3] == (4, 4, 2)


def test_speculative_counters_do_not_require_measurement(monkeypatch):
    result, _, _ = _run_scripted_speculation(
        monkeypatch,
        first_token=1,
        draft_tokens=[2, 3, 0],
        target_tokens=[2, 4, 9, 5],
        max_tokens=4,
        gamma=2,
    )

    # End-to-end timings remain; stage timings need measure.
    assert result.timings.total_seconds >= result.timings.time_to_first_token_seconds >= 0
    assert (result.timings.draft_seconds, result.timings.verify_seconds, result.timings.mask_seconds) == (
        None, None, None)
    assert result.speculation[:3] == (2, 1, 2)
    assert result.speculation.replay_stats["verification_replays"] == 0
    assert result.speculation.replay_stats["graph_replay_fallbacks"] == 0
    assert result.speculation.replay_stats["stage_seconds"] is None


def _record_prefills(monkeypatch, first_token, draft_tokens, target_tokens):
    draft_model, target_model = object(), object()
    caches = {draft_model: ScriptedCache(draft_tokens), target_model: ScriptedCache(target_tokens)}
    prefilled = []

    def scripted_prefill(model, prompt_token_ids):
        prefilled.append("draft" if model is draft_model else "target")
        return SimpleNamespace(logits=torch.zeros((1, 16)), past_key_values=caches[model],
                               token_id=torch.tensor([first_token]))

    monkeypatch.setattr(speculative_module, "prefill", scripted_prefill)
    monkeypatch.setattr(speculative_module.CacheState, "from_prefill",
                        classmethod(lambda cls, cache, device: cache))
    return draft_model, target_model, prefilled


def test_first_token_is_emitted_before_the_draft_prefill(monkeypatch):
    draft_model, target_model, prefilled = _record_prefills(monkeypatch, 1, [2, 9], [2, 3])
    events = generate_speculative_events(draft_model, target_model, [0], 3, 2, [15])

    assert next(events) == AcceptedTokenEvent(1)
    assert prefilled == ["target"]
    assert [event.token_id for event in events if isinstance(event, AcceptedTokenEvent)] == [2, 3]
    assert prefilled == ["target", "draft"]


@pytest.mark.parametrize(("first_token", "max_tokens", "finish_reason"), [(15, 3, "eos"), (1, 1, "length")])
def test_single_token_outputs_never_prefill_the_draft(monkeypatch, first_token, max_tokens, finish_reason):
    draft_model, target_model, prefilled = _record_prefills(monkeypatch, first_token, [], [])
    result = generate_speculative(draft_model, target_model, [0], max_tokens, 2, [15])

    assert (result.token_ids, result.finish_reason) == ([first_token], finish_reason)
    assert prefilled == ["target"]
    assert result.speculation[:3] == (0, 0, 0)
    assert result.timings.acceptance_rate is None


@pytest.mark.parametrize(
    (
        "max_tokens",
        "draft_tokens",
        "target_tokens",
        "expected_tokens",
    ),
    [
        (1, [], [], [1]),
        (2, [0], [2], [1, 2]),
        (3, [2, 0], [2, 3], [1, 2, 3]),
    ],
)
def test_speculative_final_capacity_is_exact(
    monkeypatch,
    max_tokens,
    draft_tokens,
    target_tokens,
    expected_tokens,
):
    result, draft_cache, target_cache = _run_scripted_speculation(
        monkeypatch,
        first_token=1,
        draft_tokens=draft_tokens,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
    )

    assert result.token_ids == expected_tokens
    assert result.finish_reason == "length"
    assert len(result.token_ids) == max_tokens
    if max_tokens == 1:
        assert draft_cache.inputs == target_cache.inputs == []


def test_text_events_match_collected_greedy_output(monkeypatch):
    events, _, _ = _run_scripted_speculation(
        monkeypatch,
        first_token=1,
        draft_tokens=[2, 3, 0],
        target_tokens=[2, 4, 9, 5],
        max_tokens=4,
        gamma=2,
        events=True,
    )

    result, text = _result_from_events(
        events,
        _MappedTokenizer({1: "A", 2: "B", 4: "C", 5: "D"}),
    )
    assert text == "ABCD"
    assert result.token_ids == [1, 2, 4, 5]
    assert result.finish_reason == "length"


@pytest.mark.parametrize("pending,stops,expected", [
    ("Hello", ["[END_OF_RESPONSE]"], ("Hello", "", False)),
    ("Hello [EN", ["[END]"], ("Hello ", "[EN", False)),
    ("Hello [EX", ["[END]"], ("Hello [EX", "", False)),
    ("Hello [END] ignored", ["[END]"], ("Hello ", "", True)),
    ("xabab", ["ababx", "abc"], ("x", "abab", False)),
    ("xabab", ["abc", "ababx"], ("x", "abab", False)),
    ("xEND STOP", ["STOP", "END"], ("x", "", True)),
    ("café 終", ["終わり"], ("café ", "終", False)),
    ("Hello", ["!"], ("Hello", "", False)),
    ("", ["END"], ("", "", False)),
    ("Hello", None, ("Hello", "", False)),
    ("Hello", [""], ("Hello", "", False)),
])
def test_stream_text_flushes_every_safe_character(pending, stops, expected):
    assert speculative_module._flush_stream_text(pending, stops) == expected


def test_text_events_emit_safe_text_before_consuming_next_token():
    consumed = []

    def source():
        for token in (1, 2):
            consumed.append(token)
            yield AcceptedTokenEvent(token)
        yield GenerationFinishedEvent(GenerationResult([1, 2], None, "length"))

    stream = decode_speculative_events(
        source(), _MappedTokenizer({1: "Hello", 2: " world"}),
        stop=["[END_OF_RESPONSE]"],
    )
    try:
        assert next(stream) == TextDeltaEvent("Hello")
        assert consumed == [1]
        assert next(stream) == TextDeltaEvent(" world")
        assert consumed == [1, 2]
        assert next(stream).result.finish_reason == "length"
        assert list(stream) == []
    finally:
        stream.close()


def test_text_stop_closes_source_without_consuming_later_tokens():
    consumed = []
    closed = []

    def source():
        try:
            for token in (1, 2, 3, 4):
                consumed.append(token)
                yield AcceptedTokenEvent(token)
            yield GenerationFinishedEvent(GenerationResult([1, 2, 3, 4], None, "length"))
        finally:
            closed.append(True)

    stream = decode_speculative_events(
        source(), _MappedTokenizer({1: "Hello ", 2: "END", 3: "wasted", 4: " work"}),
        stop=["END"],
    )
    assert next(stream) == TextDeltaEvent("Hello ")
    terminal = next(stream)
    assert consumed == [1, 2]
    assert closed == [True]
    assert terminal.result.token_ids == [1, 2]
    assert terminal.result.finish_reason == "stop"
    assert list(stream) == []


@pytest.mark.parametrize("pieces,stops,text,reason", [
    (["Hello [", "EN", "D] ignored"], ["[END]"], "Hello ", "stop"),
    (["Hello [EN", "X", " world"], ["[END]"], "Hello [ENX world", "length"),
    (["Hello ", "[EN"], ["[END]"], "Hello [EN", "length"),
    (["xaba", "b", "x"], ["abc", "ababx"], "x", "stop"),
    (["café 終", "わ", "り"], ["終わり"], "café ", "stop"),
])
def test_text_events_preserve_fragmented_stops_and_final_prefix(pieces, stops, text, reason):
    ids = list(range(len(pieces)))
    events = [AcceptedTokenEvent(token) for token in ids]
    events.append(GenerationFinishedEvent(GenerationResult(ids, None, "length")))
    decoded = list(decode_speculative_events(
        events, _MappedTokenizer(dict(enumerate(pieces))), stop=stops,
    ))
    assert "".join(event.text for event in decoded if isinstance(event, TextDeltaEvent)) == text
    assert isinstance(decoded[-1], GenerationFinishedEvent)
    assert decoded[-1].result.finish_reason == reason
    assert sum(isinstance(event, GenerationFinishedEvent) for event in decoded) == 1


def test_text_events_stream_past_literal_replacement_character_and_stop_early():
    consumed = []
    closed = []

    def source():
        try:
            for token in (1, 2, 3, 4, 5, 6):
                consumed.append(token)
                yield AcceptedTokenEvent(token)
            yield GenerationFinishedEvent(GenerationResult([1, 2, 3, 4, 5, 6], None, "length"))
        finally:
            closed.append(True)

    tokenizer = _MappedTokenizer(
        {1: "Customer: Jos", 2: "�", 3: " Garcia", 4: " END", 5: " wasted", 6: " work"}
    )
    arrivals = []
    finished = []
    for event in decode_speculative_events(source(), tokenizer, stop=["END"]):
        if isinstance(event, TextDeltaEvent):
            arrivals.append((len(consumed), event.text))
        else:
            finished.append(event)

    def streamed_by(count):
        return "".join(text for seen, text in arrivals if seen <= count)

    assert streamed_by(1) == "Customer: Jos"
    # A trailing U+FFFD may still be half a character, so it can wait one token.
    assert streamed_by(2) in ("Customer: Jos", "Customer: Jos�")
    assert streamed_by(3) == "Customer: Jos� Garcia"
    assert streamed_by(4) == "Customer: Jos� Garcia "
    assert consumed == [1, 2, 3, 4]
    assert closed == [True]
    assert len(finished) == 1
    assert finished[0].result.token_ids == [1, 2, 3, 4]
    assert finished[0].result.finish_reason == "stop"


@pytest.mark.parametrize("stop", [None, ["END"]])
def test_text_events_flush_trailing_literal_replacement_character(stop):
    events = [
        AcceptedTokenEvent(1),
        AcceptedTokenEvent(2),
        GenerationFinishedEvent(GenerationResult([1, 2], None, "eos")),
    ]
    result, text = _result_from_events(
        events, _MappedTokenizer({1: "Customer: Jos", 2: "�"}), stop=stop,
    )
    assert text == "Customer: Jos�"
    assert result.finish_reason == "eos"


def test_text_events_decode_split_utf8_and_hide_fragmented_stop(monkeypatch):
    events, _, _ = _run_scripted_speculation(
        monkeypatch,
        first_token=1,
        draft_tokens=[2, 3, 0],
        target_tokens=[2, 3, 4],
        max_tokens=4,
        gamma=2,
        events=True,
    )
    tokenizer = _MappedTokenizer(
        {
            (1,): "\ufffd",
            (1, 2): "caf\u00e9 ",
            (1, 2, 3): "caf\u00e9 EN",
            (1, 2, 3, 4): "caf\u00e9 END",
        }
    )
    result, text = _result_from_events(events, tokenizer, stop=["END"])
    assert result.token_ids == [1, 2, 3, 4]
    assert text == "caf\u00e9 "
    assert "\ufffd" not in text
    assert "END" not in text


@pytest.mark.parametrize(
    (
        "draft_tokens",
        "target_tokens",
        "eos",
        "stops",
        "expected_tokens",
        "expected_reason",
    ),
    [
        ([15, 0], [15, 9], 15, [], [1, 15], "eos"),
        ([8, 0], [8, 9], 15, [[8], [7, 8]], [], "stop"),
    ],
)
def test_speculative_eos_and_overlapping_stops_ignore_plus_one(
    monkeypatch,
    draft_tokens,
    target_tokens,
    eos,
    stops,
    expected_tokens,
    expected_reason,
):
    events, _, _ = _run_scripted_speculation(
        monkeypatch,
        first_token=7 if stops else 1,
        draft_tokens=draft_tokens,
        target_tokens=target_tokens,
        max_tokens=4,
        eos=eos,
        stops=stops,
        events=True,
    )
    accepted = [event.token_id for event in events if isinstance(event, AcceptedTokenEvent)]
    finished = [event for event in events if isinstance(event, GenerationFinishedEvent)]
    assert accepted == expected_tokens
    assert len(finished) == 1
    assert finished[0].result.token_ids == accepted
    assert finished[0].result.finish_reason == expected_reason


@pytest.mark.parametrize(
    (
        "generated",
        "scripted",
        "gamma",
        "remaining",
        "eos",
        "stops",
        "expected_tokens",
        "expected_inputs",
    ),
    [
        ([1], [2, 3, 4], 2, 5, 15, [], [2, 3], [1, 2]),
        ([1], [2, 3], 4, 1, 15, [], [2], [1]),
        ([1], [15, 3], 4, 4, 15, [], [15], [1]),
        ([7], [8, 9], 4, 4, 15, [[7, 8]], [8], [7]),
        ([15], [2], 4, 4, 15, [], [], []),
    ],
)
def test_scripted_draft_proposal_bounds_order_and_termination(
    generated,
    scripted,
    gamma,
    remaining,
    eos,
    stops,
    expected_tokens,
    expected_inputs,
):
    cache = ScriptedCache(scripted)
    result = propose_tokens(object(), cache, generated, gamma, remaining, eos, stops)

    assert result == ProposalResult(expected_tokens, 4, 4 + len(expected_tokens))
    assert cache.inputs == expected_inputs


def test_draft_consumes_the_last_accepted_proposal_with_the_current_token():
    # The first scripted row follows the pending proposal 1 and is not used.
    cache = ScriptedCache([9, 3, 4])
    result = propose_tokens(object(), cache, [1, 2], 2, 5, 15, unconsumed=2)
    assert result == ProposalResult([3, 4], 5, 7)
    assert cache.inputs == [1, 2, 3]
    with pytest.raises(ValueError, match="unconsumed"):
        propose_tokens(object(), ScriptedCache([]), [1], 2, 5, 15, unconsumed=2)


@pytest.mark.gpu
def test_real_draft_proposal_matches_direct_greedy_prefix(gpu_model_selection):
    pair = load_model_pair(selection=gpu_model_selection)
    prompt = format_prompt(
        pair.draft.tokenizer,
        [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with CUDA ready."},
        ],
    )
    draft_prefill = prefill(pair.draft.model, prompt.token_ids)
    target_prefill = prefill(pair.target.model, prompt.token_ids)
    draft_cache = CacheState.from_prefill(
        draft_prefill.past_key_values, draft_prefill.logits.device
    )
    target_token = target_prefill.token_id.item()
    proposal = propose_tokens(
        pair.draft.model,
        draft_cache,
        [target_token],
        gamma=4,
        remaining_tokens=4,
        eos_token_ids=pair.draft.tokenizer.eos_token_id,
    )
    # A draft need not predict the target's first token. Compare its continuation
    # conditioned on the actual target-selected prefix, without golden wording.
    direct = generate_tokens(
        pair.draft.model, prompt.token_ids + [target_token], max_tokens=4,
        eos_token_ids=pair.target.tokenizer.eos_token_id,
    )
    assert proposal.token_ids == direct.token_ids
    assert proposal == ProposalResult(
        direct.token_ids, len(prompt.token_ids), len(prompt.token_ids) + len(direct.token_ids)
    )
    assert draft_cache.attention_mask.shape == (1, len(prompt.token_ids) + len(direct.token_ids))
    print(f"target_first_token_id={target_token}")
    print(f"draft_proposal_token_ids={proposal.token_ids}")


@pytest.mark.parametrize(
    ("target_tokens", "expected_tokens", "accepted"),
    [
        ([2, 3, 4, 5], [2, 3, 4, 5], 3),
        ([9, 3, 4, 5], [9], 0),
        ([2, 9, 4, 5], [2, 9], 1),
        ([2, 3, 9, 5], [2, 3, 9], 2),
    ],
)
def test_scripted_target_verification_acceptance_and_cache_lengths(
    target_tokens, expected_tokens, accepted
):
    proposal = ProposalResult([2, 3, 4], 4, 7)
    draft_cache = ScriptedCache([0])
    draft_cache.length = proposal.draft_cache_length_after
    target_cache = ScriptedCache(target_tokens)
    target_cache.length = 10

    result = verify_proposal(draft_cache, object(), target_cache, 1, proposal)

    assert result == VerificationResult(expected_tokens, accepted)
    assert target_cache.inputs == [1, 2, 3, 4]
    assert target_cache.length == 10 + accepted + 1
    # A full acceptance leaves the last proposal for the next draft step to consume.
    assert draft_cache.length == (4 + accepted + 1 if accepted < 3 else 7)
    assert draft_cache.inputs == []


@pytest.mark.gpu
def test_real_speculation_matches_target_oracle_and_rejects_cleanly(gpu_model_selection):
    pair = load_model_pair(selection=gpu_model_selection)
    prompt = format_prompt(
        pair.draft.tokenizer,
        [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with CUDA ready."},
        ],
    )
    draft_prefill = prefill(pair.draft.model, prompt.token_ids)
    target_prefill = prefill(pair.target.model, prompt.token_ids)
    draft_cache = CacheState.from_prefill(
        draft_prefill.past_key_values, draft_prefill.logits.device
    )
    target_cache = CacheState.from_prefill(
        target_prefill.past_key_values, target_prefill.logits.device
    )
    target_token = target_prefill.token_id.item()
    start = target_cache.length
    with torch.inference_mode():
        expected_next = target_cache.extend(
            pair.target.model,
            torch.tensor([[target_token]], device=target_prefill.logits.device),
        )[:, -1, :].argmax(dim=-1).item()
    target_cache.crop(start)
    # Force a rejected multi-token proposal so rollback is exercised for any compatible pair.
    wrong_token = (expected_next + 1) % pair.target.model.config.vocab_size
    with torch.inference_mode():
        draft_cache.extend(
            pair.draft.model,
            torch.tensor([[target_token, wrong_token]], device=draft_prefill.logits.device),
        )
    proposal = ProposalResult([wrong_token, wrong_token], start, start + 2)
    verified = verify_proposal(
        draft_cache,
        pair.target.model,
        target_cache,
        target_token,
        proposal,
    )
    assert verified == VerificationResult([expected_next], 0)
    assert target_cache.length == draft_cache.length == start + 1

    replay_token = verified.token_ids[-1]
    max_replay_differences = {}
    for name, loaded, dirty_cache in (
        ("draft", pair.draft, draft_cache),
        ("target", pair.target, target_cache),
    ):
        with torch.inference_mode():
            dirty_logits = dirty_cache.extend(
                loaded.model,
                torch.tensor([[replay_token]], device=draft_prefill.logits.device),
            )[:, -1, :]
        clean_prefill = prefill(loaded.model, prompt.token_ids)
        clean_cache = CacheState.from_prefill(
            clean_prefill.past_key_values, clean_prefill.logits.device
        )
        with torch.inference_mode():
            clean_cache.extend(
                loaded.model,
                torch.tensor([[target_token]], device=clean_prefill.logits.device),
            )
            clean_logits = clean_cache.extend(
                loaded.model,
                torch.tensor([[replay_token]], device=clean_prefill.logits.device),
            )[:, -1, :]
        torch.testing.assert_close(dirty_logits, clean_logits, rtol=1e-2, atol=5e-2)
        assert dirty_logits.argmax(dim=-1).item() == (clean_logits.argmax(dim=-1).item())
        max_replay_differences[name] = (dirty_logits - clean_logits).abs().max().item()

    eos_token_id = pair.target.tokenizer.eos_token_id
    oracle_ids = {}
    for name, user_prompt in PROMPTS.items():
        formatted = format_prompt(
            pair.target.tokenizer,
            [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": user_prompt},
            ],
        )
        oracle = generate_tokens(
            pair.target.model,
            formatted.token_ids,
            max_tokens=MAX_TOKENS,
            eos_token_ids=eos_token_id,
        )
        oracle_ids[name] = oracle.token_ids
        for gamma in (1, 2, 3, 4):
            measure = name == "cuda_ready" and gamma == 2
            speculative, streamed_text = _result_from_events(
                generate_speculative_events(
                    pair.draft.model,
                    pair.target.model,
                    formatted.token_ids,
                    max_tokens=MAX_TOKENS,
                    gamma=gamma,
                    eos_token_ids=eos_token_id,
                    measure=measure,
                ),
                pair.target.tokenizer,
            )
            assert speculative.token_ids == oracle.token_ids
            assert speculative.finish_reason == oracle.finish_reason
            assert streamed_text == pair.target.tokenizer.decode(
                oracle.token_ids, skip_special_tokens=True
            )
            if measure:
                assert speculative.timings is not None
                assert speculative.timings.proposed_token_count > 0
                assert speculative.timings.accepted_proposal_count >= 0
                assert 0 <= speculative.timings.acceptance_rate <= 1
                assert speculative.timings.speculative_iteration_count > 0
                assert speculative.timings.draft_seconds > 0
                assert speculative.timings.verify_seconds > 0
                assert speculative.timings.mask_seconds == 0

    vocabulary = build_token_byte_vocabulary(
        pair.target.tokenizer, pair.target.model.config.vocab_size
    )
    story = format_prompt(
        pair.target.tokenizer, [{"role": "user", "content": "Write a story about a clock."}]
    )
    code = {"regex": "[A-Z]{3}-[0-9]{4} [a-z]{4,12}", "token_byte_vocabulary": vocabulary}
    for constraint in ({}, code):
        same = accepted = 0
        outputs = set()
        for seed in range(5):
            sampling = dict(max_tokens=24, eos_token_ids=eos_token_id, temperature=0.8,
                            top_p=0.9, seed=seed, **constraint)
            oracle = generate_tokens(pair.target.model, story.token_ids, **sampling)
            (sampled, sampled_text), (repeated, _) = (
                _result_from_events(
                    generate_speculative_events(
                        pair.draft.model, pair.target.model, story.token_ids, gamma=4, **sampling
                    ),
                    pair.target.tokenizer,
                )
                for _ in range(2)
            )
            assert repeated.token_ids == sampled.token_ids
            assert sampled.speculation.replay_stats["verification_replays"] == 0
            if constraint:
                assert sampled.finish_reason in ("stop", "eos")
                assert re.fullmatch(code["regex"], sampled_text)
            accepted += sampled.speculation.accepted_proposal_count
            same += sampled.token_ids == oracle.token_ids
            outputs.add(sampled_text)
        # FP16 rounding of a batched forward changes about one sample in a thousand.
        assert same >= 4
        assert accepted > 0 and len(outputs) > 1

    regex_oracle = generate_tokens(
        pair.target.model,
        prompt.token_ids,
        max_tokens=MAX_TOKENS,
        eos_token_ids=eos_token_id,
        regex="CUDA Ready",
        token_byte_vocabulary=vocabulary,
    )
    for gamma in (1, 2, 3, 4):
        constrained, constrained_text = _result_from_events(
            generate_speculative_events(
                pair.draft.model,
                pair.target.model,
                prompt.token_ids,
                max_tokens=MAX_TOKENS,
                gamma=gamma,
                eos_token_ids=eos_token_id,
                regex="CUDA Ready",
                token_byte_vocabulary=vocabulary,
                measure=gamma == 2,
            ),
            pair.target.tokenizer,
        )
        assert constrained.token_ids == regex_oracle.token_ids
        assert constrained.finish_reason == regex_oracle.finish_reason
        assert constrained_text == pair.target.tokenizer.decode(
            regex_oracle.token_ids, skip_special_tokens=True
        )
        if gamma == 2:
            assert constrained.timings is not None
            assert constrained.timings.grammar_compile_seconds > 0
            assert constrained.timings.mask_seconds > 0

    schema = json.dumps(
        {
            "type": "object",
            "properties": {"content": {"enum": ["CUDA ready", "Ready"]}},
            "required": ["content"],
        },
        separators=(",", ":"),
    )
    json_prompt = format_prompt(
        pair.target.tokenizer,
        [
            {"role": "system", "content": "Return compact JSON only."},
            {
                "role": "user",
                "content": "Use no spaces or newlines in the JSON response.",
            },
        ],
    )
    json_oracle = generate_tokens(
        pair.target.model,
        json_prompt.token_ids,
        max_tokens=64,
        eos_token_ids=eos_token_id,
        json_schema=schema,
        token_byte_vocabulary=vocabulary,
    )
    for gamma in (1, 2, 3, 4):
        constrained, constrained_text = _result_from_events(
            generate_speculative_events(
                pair.draft.model,
                pair.target.model,
                json_prompt.token_ids,
                max_tokens=64,
                gamma=gamma,
                eos_token_ids=eos_token_id,
                token_byte_vocabulary=vocabulary,
                json_schema=schema,
            ),
            pair.target.tokenizer,
        )
        assert constrained.token_ids == json_oracle.token_ids
        assert constrained.finish_reason == json_oracle.finish_reason
        assert constrained_text == pair.target.tokenizer.decode(
            json_oracle.token_ids, skip_special_tokens=True
        )
        assert json.loads(pair.target.tokenizer.decode(constrained.token_ids))

    print(f"speculative_oracle_token_ids={oracle_ids}")
    print(f"rejected_replay_max_abs_differences={max_replay_differences}")


def test_zero_lag_confidence_stopping_extends_and_cuts_off():
    class ProbCache:
        device = torch.device("cpu")
        supports_token_list = True

        def __init__(self, script):
            self._script = list(script)
            self.length = 4
            self.calls = []

        def extend_token_and_prob(self, model, input_ids):
            self.calls.append(list(input_ids))
            self.length += len(input_ids)
            return self._script.pop(0)

    # High-confidence span drafts past gamma=3 up to max_gamma=6, stopping once cum_prob < 0.35.
    cache = ProbCache([(2, 0.95), (3, 0.95), (4, 0.95), (5, 0.95), (6, 0.30), (7, 0.99)])
    proposal = propose_tokens(
        object(),
        cache,
        [1],
        gamma=3,
        remaining_tokens=10,
        eos_token_ids=15,
        confidence_threshold=0.35,
        max_gamma=6,
    )
    # 0.95^4 * 0.30 = 0.244 < 0.35 -> stops after proposing token 6 without drafting token 7.
    assert proposal.token_ids == [2, 3, 4, 5, 6]
    assert len(cache.calls) == 5

    # Uncertain first token stops immediately after 1 draft step.
    low_cache = ProbCache([(2, 0.20), (3, 0.99), (4, 0.99)])
    low = propose_tokens(
        object(),
        low_cache,
        [1],
        gamma=3,
        remaining_tokens=10,
        eos_token_ids=15,
        confidence_threshold=0.35,
        max_gamma=10,
    )
    assert low.token_ids == [2]
    assert len(low_cache.calls) == 1


def test_grammar_forced_token_skipping_defers_draft_and_omits_terminal(monkeypatch):
    from onyx_cuda.masking import TokenMask
    import onyx_cuda.speculative as speculative_module

    def cpu_grammar_argmax(logits, valid):
        masked = torch.full_like(logits, -torch.inf)
        masked[..., valid] = logits[..., valid]
        return masked.argmax(dim=-1)

    monkeypatch.setattr(speculative_module, "grammar_argmax", cpu_grammar_argmax)

    class ForcedGrammar:
        """State 0 -> forced token 2 -> state 1 (choices [3, 4]) -> state 2 (forced token 5) -> state 3 (complete)."""

        def __init__(self):
            self.live = {0}

        def init_state(self):
            return 0

        def get_valid_token_ids(self, state):
            return {0: [2], 1: [3, 4], 2: [5], 3: []}[state]

        def is_match_state(self, state):
            return state == 3

        def advance_state(self, state, token_id):
            nxt = state + 1
            self.live.add(nxt)
            return nxt

        def release_states(self, states):
            self.live.difference_update(states)

    # First test: forced token 2 skips draft forward; next non-forced step consumes [1, 2] together;
    # final forced token 5 completes grammar with zero draft forward and is omitted from verify_tokens.
    draft_calls = []

    class RecordingDraftCache(ScriptedCache):
        def extend(self, model, input_ids):
            draft_calls.append(input_ids[0].tolist())
            return super().extend(model, input_ids)

    grammar = ForcedGrammar()
    live = {0}
    draft_cache = RecordingDraftCache([0, 3])
    proposal = propose_tokens(
        object(),
        draft_cache,
        [1],
        gamma=4,
        remaining_tokens=10,
        eos_token_ids=[15],
        grammar_constraint=grammar,
        grammar_state=0,
        live_grammar_states=live,
    )
    assert proposal.token_ids == [2, 3, 5]
    # Forced tokens 2 and 5 never ran a draft forward; the single forward consumed [1, 2] together.
    assert draft_calls == [[1, 2]]
    assert draft_cache.length == 6  # start 4 + [1, 2]

    # Verification omits terminal token 5 (verify_tokens=[1, 2, 3] instead of [1, 2, 3, 5]),
    # leaving target_cache.length == before + 3 so token 5 stays outside KV.
    target_cache = ScriptedCache([2, 3, 5])
    target_cache.length = 10
    verified, _states = speculative_module._verify_proposal(
        draft_cache,
        object(),
        target_cache,
        1,
        proposal,
        grammar_constraint=grammar,
        grammar_state=0,
        live_grammar_states=live,
        eos_token_ids=[15],
    )
    assert verified == VerificationResult([2, 3, 5], 3)
    assert target_cache.inputs == [1, 2, 3]
    assert target_cache.length == 13

    # Also test single-token forced grammar completion (len(proposal)==1): verify_tokens=[current] only.
    single_live = {2}
    single_draft = RecordingDraftCache([])
    draft_calls.clear()
    single_prop = propose_tokens(
        object(),
        single_draft,
        [3],
        gamma=3,
        remaining_tokens=5,
        eos_token_ids=[15],
        grammar_constraint=grammar,
        grammar_state=2,
        live_grammar_states=single_live,
    )
    assert single_prop.token_ids == [5] and draft_calls == []
    single_target = ScriptedCache([5])
    single_target.length = 12
    single_verified, _ = speculative_module._verify_proposal(
        single_draft,
        object(),
        single_target,
        3,
        single_prop,
        grammar_constraint=grammar,
        grammar_state=2,
        live_grammar_states=single_live,
        eos_token_ids=[15],
    )
    assert single_verified == VerificationResult([5], 1)
    assert single_target.inputs == [3]
    assert single_target.length == 13

    # Verify TokenMask.single_token fast path is recognized by _forced_token_id.
    blocked = torch.ones(8, dtype=torch.bool)
    blocked[6] = False
    assert speculative_module._forced_token_id(TokenMask(blocked, 1, single_token=6)) == 6


def test_max_tokens_two_skips_draft_prefill_and_speculation(monkeypatch):
    import onyx_cuda.speculative as speculative_module

    prefill_models = []
    target_model = SimpleNamespace(role="target")
    draft_model = SimpleNamespace(role="draft")
    target_cache = ScriptedCache([7, 9])

    def fake_prefill(model, prompt_token_ids, **kwargs):
        prefill_models.append(model.role)
        logits = torch.full((1, 16), -1.0)
        logits[0, 3] = 5.0
        return SimpleNamespace(logits=logits, past_key_values=target_cache, token_id=torch.tensor([3]))

    monkeypatch.setattr(speculative_module, "prefill", fake_prefill)
    monkeypatch.setattr(
        speculative_module.CacheState, "from_prefill", classmethod(lambda cls, cache, device: cache)
    )
    result = generate_speculative(
        draft_model, target_model, [0, 1, 2, 3], max_tokens=2, gamma=3, eos_token_ids=[15]
    )
    assert result.token_ids == [3, 7]
    assert result.finish_reason == "length"
    assert prefill_models == ["target"]  # Draft prefill was skipped completely.
    assert result.speculation.speculative_iteration_count == 0
    assert target_cache.inputs == [3]
    assert target_cache.length == 5  # prompt(4) + len(generated)(2) - 1


def test_ngram_index_and_pre_draft_prompt_lookup_unconstrained_and_grammar():
    import onyx_cuda.speculative as speculative_module

    # Prompt contains repeating 5-gram [10, 11, 12, 13, 14] followed by [20, 21, 22].
    idx = speculative_module._NgramIndex([10, 11, 12, 13, 14, 20, 21, 22, 99, 10, 11, 12, 13, 14])
    assert idx.lookup(min_n=5, max_k=4) == [20, 21, 22, 99]
    assert idx.lookup(min_n=6, max_k=4) == []
    idx.extend([20, 21])
    assert idx.lookup(min_n=5, max_k=3) == [22, 99, 10]

    # Pre-draft lookup proposes directly with 0 draft forwards.
    draft_cache = ScriptedCache([1, 2, 3])
    proposal = propose_tokens(
        object(),
        draft_cache,
        [10, 11, 12, 13, 14],
        gamma=3,
        remaining_tokens=10,
        eos_token_ids=[15],
        ngram_index=speculative_module._NgramIndex([10, 11, 12, 13, 14, 20, 21, 22, 10, 11, 12, 13, 14]),
    )
    assert proposal.token_ids == [20, 21, 22]
    assert draft_cache.inputs == []  # Zero draft forwards!
    assert proposal.draft_cache_length_after == 4

    # Under a grammar constraint, lookup truncates at the first illegal token.
    class LookupGrammar:
        def get_valid_token_ids(self, state):
            return {0: [20], 1: [21], 2: [99]}[state]

        def is_match_state(self, state):
            return False

        def advance_state(self, state, token_id):
            return state + 1

    live = {0}
    g_draft = ScriptedCache([1, 2, 3])
    g_prop = propose_tokens(
        object(),
        g_draft,
        [10, 11, 12, 13, 14],
        gamma=3,
        remaining_tokens=10,
        eos_token_ids=[15],
        grammar_constraint=LookupGrammar(),
        grammar_state=0,
        live_grammar_states=live,
        ngram_index=speculative_module._NgramIndex([10, 11, 12, 13, 14, 20, 21, 22, 10, 11, 12, 13, 14]),
    )
    assert g_prop.token_ids == [20, 21]  # Stopped before illegal token 22.
    assert g_draft.inputs == []
