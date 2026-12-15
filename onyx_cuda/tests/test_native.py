import json
import threading
import time

import pytest

from onyx_cuda import _rust


def test_constructor_and_compilation_errors_are_value_errors():
    assert _rust.__name__ == "onyx_cuda._rust"

    with pytest.raises(ValueError, match="Vocabulary cannot be empty"):
        _rust.GrammarConstraint([])

    constraint = _rust.GrammarConstraint([b"The", b" year", b"x"])
    assert constraint.vocab_size() == 3

    with pytest.raises(ValueError, match="No constraint compiled"):
        constraint.init_state()
    with pytest.raises(ValueError, match="Compilation error"):
        constraint.compile_regex("(")


def test_regex_state_handles_branch_complete_die_and_release():
    constraint = _rust.GrammarConstraint([b"The", b" year", b"x"])
    constraint.compile_regex("The year")

    initial = constraint.init_state()
    after_the = constraint.advance_state(initial, 0)
    complete = constraint.advance_state(after_the, 1)
    dead = constraint.advance_state(initial, 2)

    assert 0 in constraint.get_valid_token_ids(initial)
    assert 1 not in constraint.get_valid_token_ids(initial)
    assert 1 in constraint.get_valid_token_ids(after_the)
    assert 0 not in constraint.get_valid_token_ids(after_the)
    assert constraint.is_match_state(complete)
    assert not constraint.is_dead_state(complete)
    assert constraint.is_dead_state(dead)

    with pytest.raises(ValueError, match="out of range"):
        constraint.advance_state(initial, 3)

    constraint.release_state(after_the)
    with pytest.raises(ValueError, match="Unknown grammar state handle"):
        constraint.get_valid_token_ids(after_the)

    constraint.release_states([initial, complete, dead])
    with pytest.raises(ValueError, match="Unknown grammar state handle"):
        constraint.release_state(initial)


@pytest.mark.parametrize("pattern", [r"[^\s\S]", "a$b", r"x(?-u:\b)y"])
def test_regex_that_can_never_match_fails_to_compile(pattern):
    with pytest.raises(ValueError, match="can never match"):
        _rust.GrammarConstraint([b"a", b"b", b"x"]).compile_regex(pattern)


def test_regex_tokens_into_branches_that_can_never_match_are_invalid():
    # After "b" only "b$c" remains, which no continuation can match.
    constraint = _rust.GrammarConstraint([b"a", b"b", b"c", b"bc"])
    constraint.compile_regex("(?:a|b$c)")
    initial = constraint.init_state()
    try:
        assert constraint.get_valid_token_ids(initial) == [0]
    finally:
        constraint.release_state(initial)


def test_json_state_handles_branch_and_release_from_python():
    vocab = [b"{", b'"a"', b'"b"', b":", b'"', b"1"]
    schema = '{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"number"}}}'
    constraint = _rust.GrammarConstraint(vocab)
    constraint.compile_json_schema(schema)

    initial = constraint.init_state()
    in_object = constraint.advance_state(initial, 0)
    after_a_colon = constraint.advance_state(
        constraint.advance_state(in_object, 1),
        3,
    )
    after_b_colon = constraint.advance_state(
        constraint.advance_state(in_object, 2),
        3,
    )

    valid_for_a = constraint.get_valid_token_ids(after_a_colon)
    valid_for_b = constraint.get_valid_token_ids(after_b_colon)
    assert 4 in valid_for_a
    assert 5 not in valid_for_a
    assert 5 in valid_for_b
    assert 4 not in valid_for_b

    constraint.release_states([after_a_colon, after_b_colon])
    with pytest.raises(ValueError, match="Unknown grammar state handle"):
        constraint.is_dead_state(after_a_colon)

    invalid = _rust.GrammarConstraint(vocab)
    with pytest.raises(ValueError, match="Compilation error"):
        invalid.compile_json_schema("{")


def _byte_vocabulary():
    return [bytes([byte]) for byte in range(256)] + [b'"}', b'","', b"ab", "é".encode(), b"\n", b""]


@pytest.mark.parametrize("grammar,document", [
    ({"type": "object", "properties": {"title": {"type": "string"}, "text": {"type": "string", "maxLength": 9}},
      "required": ["title", "text"]}, '{"title":"ab é","text":"q\\"x"}'),
    ("[a-c]+(de)?", "abcde"),
])
def test_cached_scans_masks_and_ids_match_uncached_scans(grammar, document):
    def compiled(**options):
        constraint = _rust.GrammarConstraint(_byte_vocabulary(), **options)
        if isinstance(grammar, dict):
            constraint.compile_json_schema(json.dumps(grammar))
        else:
            constraint.compile_regex(grammar)
        return constraint, constraint.init_state()

    cached, cached_state = compiled()
    fresh, fresh_state = compiled(scan_cache_entries=0)
    for byte in [*document.encode(), None]:
        expected = fresh.get_valid_token_ids(fresh_state)
        assert cached.get_valid_token_ids(cached_state) == expected
        scan_id, count = cached.scan_valid_tokens(cached_state)
        assert count == len(expected)
        blocked = cached.blocked_token_mask(cached_state)
        assert isinstance(blocked, bytearray) and len(blocked) == cached.vocab_size()
        assert [token for token, value in enumerate(blocked) if not value] == expected
        assert cached.scan_valid_tokens(cached_state)[0] == scan_id
        if byte is not None:
            cached_state = cached.advance_state(cached_state, byte)
            fresh_state = fresh.advance_state(fresh_state, byte)


def test_plain_string_positions_reuse_one_scan_id():
    constraint = _rust.GrammarConstraint(_byte_vocabulary())
    constraint.compile_json_schema('{"type":"object","properties":{"text":{"type":"string"}}}')
    state = constraint.init_state()
    ids = set()
    for index, byte in enumerate(b'{"text":"a longer value'):
        state = constraint.advance_state(state, byte)
        if index >= 8:
            ids.add(constraint.scan_valid_tokens(state)[0])
    assert len(ids) == 1


def test_shared_token_vocabulary_and_fill_blocked_token_mask():
    raw = _byte_vocabulary()
    vocab = _rust.TokenVocabulary(raw)
    assert len(vocab) == len(raw) and vocab.vocab_size() == len(raw)
    with pytest.raises(ValueError, match="Vocabulary cannot be empty"):
        _rust.TokenVocabulary([])

    c1 = _rust.GrammarConstraint(vocab)
    c2 = _rust.GrammarConstraint(raw)
    c1.compile_regex("ab+")
    c2.compile_regex("ab+")
    s1, s2 = c1.init_state(), c2.init_state()
    scan_id, count, is_match = c1.scan_state(s1)
    assert (scan_id, count) == c1.scan_valid_tokens(s1)
    assert is_match is False
    buf = bytearray(len(raw))
    eos = len(raw) - 1
    c1.fill_blocked_token_mask(s1, buf, [eos])
    expected = c2.blocked_token_mask(s2)
    expected[eos] = 0
    assert buf == expected
    with pytest.raises(ValueError, match="does not match vocabulary size"):
        c1.fill_blocked_token_mask(s1, bytearray(len(raw) - 1), [])
    with pytest.raises(ValueError, match="writable"):
        c1.fill_blocked_token_mask(s1, bytes(len(raw)), [])


# Determinizing these takes roughly 0.1 s in a release build.
SLOW_PATTERN = "(a|b)*a(a|b){%d}"


def _slow_schema(repeat):
    return json.dumps({"type": "string", "pattern": SLOW_PATTERN % repeat})


@pytest.mark.parametrize(
    "work",
    [
        lambda: _rust.CompiledGrammar.regex(SLOW_PATTERN % 16),
        lambda: _rust.CompiledGrammar.json_schema(_slow_schema(12)),
        lambda: _rust.GrammarConstraint([b"a"]).compile_regex(SLOW_PATTERN % 16),
        lambda: _rust.GrammarConstraint([b"a"]).compile_json_schema(_slow_schema(12)),
        lambda: _rust.validate_json_schema(_slow_schema(14)),
        lambda: _rust.validate_json_output(_slow_schema(14), '"ab"'),
    ],
    ids=["compiled_regex", "compiled_schema", "compile_regex", "compile_json_schema",
         "validate_json_schema", "validate_json_output"],
)
def test_native_compilation_and_validation_release_the_gil(work):
    started = threading.Event()
    call = []

    def run():
        started.set()
        call.append(time.perf_counter())
        try:
            work()
        except ValueError:
            pass  # The output does not match; validating it was the work.
        call.append(time.perf_counter())

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(5)
    ticks = []
    while worker.is_alive():
        ticks.append(time.perf_counter())
        time.sleep(0.001)
    worker.join()
    begin, end = call
    # Holding the GIL, the call would leave this thread no turn until it returned.
    assert sum(begin < tick < end for tick in ticks) >= 5, (end - begin, len(ticks))
