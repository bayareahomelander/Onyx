"""Permanent regressions for the supported JSON Schema output contract."""

import itertools
import json
import random
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID

import idna
import pytest
from jsonschema import Draft202012Validator
from pydantic import EmailStr, TypeAdapter

from onyx_cuda import _rust


@pytest.mark.parametrize("key,prefix,token,expected", [
    ("content", b'{"c', b'\xe5\x82', False),  # Qwen token 99267: observed 3B dead end
    ("c傀", b'{"c', b'\xe5\x82', True),
    ("content", b'{"c', b'\xc2', False),
    ("content", b'{"c', b'\\u4', False),
    ("content", b'{"c', b'\\u00', False),  # "o" is written as it is
    ('c"', b'{"c', b'\\u00', True),
    ("content", b'{"content', b'\\', False),
    ("content", b'{"content', b'\xe5', False),
    ("cé", b'{"c', b'\xc3', True),
    ("cé", b'{"c', b'\xc2', False),
    ("c🚀", b'{"c', b'\\uD83D\\uDE8', True),
    ("c🚀", b'{"c', b'\\ud83d\\udc', False),
    ("c/", b'{"c', b'\\', True),
])
def test_key_pending_sequence_must_match_remaining_key(key, prefix, token, expected):
    constraint = _rust.GrammarConstraint([prefix, token])
    constraint.compile_json_schema(json.dumps({
        "type": "object", "properties": {key: {"type": "integer"}}, "required": [key],
    }))
    initial = constraint.init_state()
    state = constraint.advance_state(initial, 0)
    try:
        assert (1 in constraint.get_valid_token_ids(state)) is expected
    finally:
        constraint.release_state(state)
        constraint.release_state(initial)


def accepts(schema, document, chunk_size=None):
    raw = document.encode("utf-8") if isinstance(document, str) else document
    tokens = (
        [raw]
        if chunk_size is None
        else [raw[i : i + chunk_size] for i in range(0, len(raw), chunk_size)]
    )
    constraint = _rust.GrammarConstraint(tokens)
    constraint.compile_json_schema(json.dumps(schema))
    state = constraint.init_state()
    try:
        for token_id in range(len(tokens)):
            if token_id not in constraint.get_valid_token_ids(state):
                return False
            next_state = constraint.advance_state(state, token_id)
            constraint.release_state(state)
            state = next_state
        return constraint.is_match_state(state)
    finally:
        constraint.release_state(state)


@pytest.mark.parametrize("pattern,maximum,prefix,token,expected", [
    ("AB", 2, b'"', b'X', False),
    ("AB", 2, b'"', b'B', False),
    ("AB", 2, b'"', b'A', True),
    ("AB", 3, b'"', b'X', True),
    ("AB", 3, b'"X', b'X', False),
    ("AB", 2, b'"', b'\\u005', False),
    ("AB", 2, b'"', b'\\u004', False),  # only plain characters, which are not escaped
    ('"B', 2, b'"', b'\\u002', True),
    ("AB", 2, b'"', b'\xc2', False),
    ("éB", 2, b'"', b'\xc3', True),
    ("éB", 2, b'"', b'\xc2', False),
    ("éB", 2, b'"', b'\\u00E', True),
    ("éB", 2, b'"', b'\\u00F', False),
    ("🚀B", 2, b'"', b'\xf0\x9f', True),
    ("🚀B", 2, b'"', b'\xf0\x90', False),
    ("🚀B", 2, b'"', b'\\uD83', True),
    ("🚀B", 2, b'"', b'\\uD84', False),
    ("🚀B", 2, b'"', b'\\uD83D\\uDE8', True),
    ("🚀B", 2, b'"', b'\\uD83D\\uDC', False),
    ("A|BC", 1, b'"', b'B', False),
    ("A|BC", 2, b'"', b'B', True),
])
def test_pattern_prefix_can_finish_within_max_length(pattern, maximum, prefix, token, expected):
    constraint = _rust.GrammarConstraint([prefix, token])
    constraint.compile_json_schema(json.dumps({
        "type": "string", "pattern": pattern, "maxLength": maximum,
    }))
    initial = constraint.init_state()
    state = constraint.advance_state(initial, 0)
    try:
        assert (1 in constraint.get_valid_token_ids(state)) is expected
    finally:
        constraint.release_states([initial, state])


@pytest.mark.parametrize("pattern", [None, "B"])
@pytest.mark.parametrize("prefix,token,expected", [
    (b'"', b'\\uDC', False),  # every completion is a lone low surrogate
    (b'"', b'\\uD83D', True),
    (b'"\\uD83D', b'\\uDC', True),
    (b'"\\uD83D', b'\\uD8', False),
    (b'"\\uD83D', b'\\u0', False),
    (b'"\\uD83D', b'A', False),
    (b'"\\uD83D\\uDC', b'A', True),
])
def test_partial_escape_must_still_encode_a_character(pattern, prefix, token, expected):
    schema = {"type": "string"} if pattern is None else {"type": "string", "pattern": pattern}
    constraint = _rust.GrammarConstraint([prefix, token])
    constraint.compile_json_schema(json.dumps(schema))
    initial = constraint.init_state()
    state = constraint.advance_state(initial, 0)
    try:
        assert (1 in constraint.get_valid_token_ids(state)) is expected
    finally:
        constraint.release_states([initial, state])


@pytest.mark.parametrize("chunk_size", [None, 1, 2])
@pytest.mark.parametrize("pattern,maximum,document", [
    ("AB", 2, '"AB"'),
    ("AB", 3, '"XAB"'),
    ("AB", 3, '"ABX"'),
    ("éB", 2, '"éB"'),
    ("éB", 2, r'"\u00e9B"'),
    ("🚀B", 2, '"🚀B"'),
    ("🚀B", 2, r'"\uD83d\uDe80B"'),
    ("", 0, '""'),
    ("^A$", 1, '"A"'),
    ("A|BC", 2, '"BC"'),
    (r"\nB", 2, r'"\nB"'),
])
def test_bounded_pattern_preserves_valid_encodings(pattern, maximum, document, chunk_size):
    schema = {"type": "string", "pattern": pattern, "maxLength": maximum}
    assert accepts(schema, document, chunk_size)
    Draft202012Validator(schema).validate(json.loads(document))


@pytest.mark.parametrize("codepoint", [0, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff,
                                       0xe000, 0xffff, 0x10000, 0x10ffff])
@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_bounded_pattern_unicode_boundaries(codepoint, ensure_ascii):
    character = chr(codepoint)
    schema = {"type": "string", "pattern": character + "B", "maxLength": 2}
    document = json.dumps(character + "B", ensure_ascii=ensure_ascii)
    assert accepts(schema, document, 1)


ALPHABET = "ABXé🚀"


def assert_prefixes_match_completion_oracle(schema, longest, longest_prefix):
    """Every prefix that can still complete allows exactly the characters an
    independent validator says can still complete it, and the closing quote
    exactly when the prefix itself is valid. Words up to `longest` characters
    decide every prefix up to `longest_prefix` characters."""
    validator = Draft202012Validator(schema)
    words = ["".join(chars) for length in range(longest + 1)
             for chars in itertools.product(ALPHABET, repeat=length)]
    valid = [word for word in words if validator.is_valid(word)]
    assert valid
    vocabulary = [b'"', *(character.encode() for character in ALPHABET)]
    constraint = _rust.GrammarConstraint(vocabulary)
    constraint.compile_json_schema(json.dumps(schema))
    for prefix in (word for word in words if len(word) <= longest_prefix):
        if not any(word.startswith(prefix) for word in valid):
            continue
        state = constraint.init_state()
        try:
            for token in [0, *(1 + ALPHABET.index(character) for character in prefix)]:
                assert token in constraint.get_valid_token_ids(state)
                previous = state
                state = constraint.advance_state(state, token)
                constraint.release_state(previous)
            allowed = constraint.get_valid_token_ids(state)
            assert (0 in allowed) == validator.is_valid(prefix)
            for token, character in enumerate(ALPHABET, 1):
                assert (token in allowed) == any(word.startswith(prefix + character) for word in valid)
        finally:
            constraint.release_state(state)


@pytest.mark.parametrize("pattern", ["AB", "A{2}", "^A?B$", "A$", "A*", "éB|🚀A", "[^A]B"])
def test_bounded_pattern_prefixes_match_independent_completion_oracle(pattern):
    assert_prefixes_match_completion_oracle(
        {"type": "string", "pattern": pattern, "maxLength": 3}, longest=3, longest_prefix=3)


@pytest.mark.parametrize("pattern", ["^AB", "AB", "^A?B$", "A$", "^[AB]+$", "^é|🚀$"])
def test_unbounded_pattern_prefixes_match_independent_completion_oracle(pattern):
    # Without maxLength a character must still leave some match reachable:
    # after a leading X, "^AB" could never close its string.
    # Each pattern needs at most two more characters to match when it still can,
    # so five-character words decide every prefix of up to two characters.
    assert_prefixes_match_completion_oracle(
        {"type": "string", "pattern": pattern}, longest=5, longest_prefix=2)


@pytest.mark.parametrize("pattern,minimum,maximum", [
    ("^(A|BBB)$", 2, 4),
    ("^(A|BBB)$", 2, None),
    ("^[AB]{1,3}$", 3, 4),
    ("^A*$", 2, 4),
    ("^AB", 4, None),
    ("A$", 3, None),
    ("A", 3, 4),
    ("^[AB]+$", 3, None),
    ("^é|🚀$", 2, 3),
    ("^(é|BB)X?$", 2, 3),
])
def test_min_length_pattern_prefixes_match_independent_completion_oracle(pattern, minimum, maximum):
    # Every character must leave a match reachable at a length minLength allows:
    # for "^(A|BBB)$" with minLength 2, a leading A can never close the string.
    schema = {"type": "string", "pattern": pattern, "minLength": minimum}
    if maximum is not None:
        schema["maxLength"] = maximum
    # Unbounded cases need at most three more characters once a two-character
    # prefix can still match, so five-character words decide those prefixes.
    assert_prefixes_match_completion_oracle(
        schema, longest=5 if maximum is None else maximum,
        longest_prefix=2 if maximum is None else maximum)


@pytest.mark.parametrize("schema", [
    {"type": "object", "properties": {"value": {"type": "string", "pattern": "^(é|üü)$", "minLength": 2}},
     "required": ["value"]},
    {"type": "array", "items": {"type": "string", "pattern": "^(é|üü)$", "minLength": 2}},
])
def test_nested_min_length_patterns_reject_short_branches(schema):
    prefix = b'{"value":"' if schema["type"] == "object" else b'["'
    constraint = _rust.GrammarConstraint([prefix, "é".encode(), "ü".encode(), b'\\u00e9', b'\\u00f'])
    constraint.compile_json_schema(json.dumps(schema))
    initial = constraint.init_state()
    state = constraint.advance_state(initial, 0)
    try:
        # "\u00f" can still finish as ü; "é" is complete, and too short.
        assert constraint.get_valid_token_ids(state) == [2, 4]
    finally:
        constraint.release_states([initial, state])


@pytest.mark.parametrize("schema", [
    {"type": "string", "pattern": "^é{2}$", "minLength": 2},
    {"type": "string", "pattern": "^(A|BBBB)$", "minLength": 2, "maxLength": 4},
    {"type": "string", "pattern": "^AB", "minLength": 5},
    {"type": "string", "pattern": "^[0-9]+$", "minLength": 500},
])
def test_satisfiable_min_length_patterns_are_accepted(schema):
    _rust.validate_json_schema(json.dumps(schema))


@pytest.mark.parametrize("schema,prefix", [
    ({"type": "object", "properties": {"value": {"type": "string", "pattern": "AB", "maxLength": 2}},
      "required": ["value"]}, b'{"value":"'),
    ({"type": "array", "items": {"type": "string", "pattern": "AB", "maxLength": 2}}, b'["AB","'),
    ({"type": "object", "properties": {"value": {"type": "string", "pattern": "^AB"}},
      "required": ["value"]}, b'{"value":"'),
    ({"type": "array", "items": {"type": "string", "pattern": "^AB"}}, b'["AB","'),
])
def test_nested_patterns_reject_dead_end_tokens(schema, prefix):
    constraint = _rust.GrammarConstraint([prefix, b'X', b'A', b'\\u005'])
    constraint.compile_json_schema(json.dumps(schema))
    initial = constraint.init_state()
    state = constraint.advance_state(initial, 0)
    try:
        assert constraint.get_valid_token_ids(state) == [2]
    finally:
        constraint.release_states([initial, state])


@pytest.mark.parametrize("chunk_size", [None, 1, 2])
@pytest.mark.parametrize("key,document", [
    ("content", '{"content":1}'),
    ('c"', r'{"c\u0022":1}'),
    ("cé", '{"cé":1}'),
    ("cé", r'{"c\u00E9":1}'),
    ("c🚀", '{"c🚀":1}'),
    ("c🚀", r'{"c\uD83d\uDe80":1}'),
    ("c/", r'{"c\/":1}'),
    ('c"', r'{"c\"":1}'),
    ("c\n", r'{"c\n":1}'),
])
def test_key_character_encodings_remain_completable(key, document, chunk_size):
    schema = {"type": "object", "properties": {key: {"type": "integer"}}, "required": [key]}
    assert accepts(schema, document, chunk_size)
    Draft202012Validator(schema).validate(json.loads(document))


CASES = [
    ({"type": "string", "minLength": 1, "maxLength": 1}, '"é"', True),
    ({"type": "string", "minLength": 1, "maxLength": 1}, '"🚀"', True),
    ({"type": "string", "minLength": 2}, '"é"', False),
    ({"type": "string", "maxLength": 1}, r'"a\n"', False),
    ({"type": "string", "maxLength": 0}, r'"\n"', False),
    ({"type": "string", "minLength": 1, "maxLength": 1}, r'"\u00e9"', True),
    ({"type": "string", "minLength": 1, "maxLength": 1}, r'"\ud83d\ude80"', True),
    ({"type": "string", "pattern": "^é🚀$", "maxLength": 2}, r'"\u00e9\ud83d\ude80"', True),
    ({"type": "string", "pattern": "p"}, '"apple"', True),
    ({"type": "string", "pattern": "p"}, '"pear"', True),
    ({"type": "string", "pattern": "p"}, '"orange"', False),
    ({"type": "string", "pattern": "^[A-Z]{2}$"}, '"AB"', True),
    ({"type": "string", "pattern": "^[A-Z]{2}$"}, '"Ab"', False),
    ({"type": "string", "pattern": r"^\d{2}$"}, '"12"', True),
    ({"type": "string"}, r'"\q"', False),
    ({"type": "string"}, '"a\nb"', False),
    ({"type": "string"}, r'"\ud800"', False),
    ({"type": "string"}, b'"\xed\xa0\x80"', False),
    ({"type": "string"}, b'"\xc0\xaf"', False),
    ({"type": "string"}, r'"\"\\\/\b\f\n\r\t"', True),
    ({"type": "number"}, "0", True),
    ({"type": "number"}, "-0.5e+2", True),
    ({"type": "number"}, "01", False),
    ({"type": "number"}, "-.5", False),
    ({"type": "number"}, "1.e2", False),
    ({"type": "number"}, "1e+", False),
    ({"type": ["integer", "null"]}, "null", True),
    ({"type": ["integer", "number"]}, "2.25", True),
    ({"type": ["integer", "null", "number"]}, "-0.5e3", True),
    ({"type": ["integer", "null"]}, "2.25", False),
    ({"type": "object", "properties": {"a": {"type": ["integer", "number"]}}}, '{"a":-0.5}', True),
    ({"type": "array", "items": {"type": "integer"}}, "[1,]", False),
    ({"type": "array", "items": {"enum": [1, 10]}, "minItems": 2}, "[1]", False),
    ({"type": "array", "items": {"enum": [1, 10]}, "minItems": 2}, "[1,10]", True),
    ({"type": "array", "items": {"enum": [1]}, "maxItems": 1}, "[1,1]", False),
    ({"type": "array", "maxItems": 0}, "[]", True),
    (
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        '{"a":1,}',
        False,
    ),
    ({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}, "{}", False),
    (
        {"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": False},
        '{"b":1}',
        False,
    ),
    (
        {"type": "object", "properties": {"é": {"type": "string"}}, "required": ["é"]},
        '{"é":"🚀"}',
        True,
    ),
    (
        {"type": "object", "properties": {"é": {"type": "string"}}, "required": ["é"]},
        r'{"\u00e9":"🚀"}',
        True,
    ),
    ({"type": "object", "properties": {'a"b': {"type": "null"}}}, r'{"a\"b":null}', True),
    ({"type": "object", "properties": {"x": {}}}, '{"x":true}', True),
    ({"anyOf": [{"type": "integer"}, {}]}, "2.5", True),
    ({"anyOf": [{"type": "integer"}, {}]}, '[1.5,"x"]', True),
    ({"type": "string", "enum": [1, "é", "long"], "maxLength": 1}, '"é"', True),
    ({"type": "string", "enum": [1, "é", "long"], "maxLength": 1}, '"long"', False),
    ({"type": "string", "enum": [1, "é", "long"], "maxLength": 1}, "1", False),
    ({"enum": [1, 10]}, "1", True),
    ({"enum": [1, 10]}, "10", True),
    ({"type": "array", "items": {"enum": [12, 123]}}, "[123]", True),
    ({"type": "array", "items": {"enum": [12, 123]}}, "[12,123]", True),
    (
        {"type": "object", "enum": [{"a": 1}], "properties": {"a": {"type": "integer"}}},
        '{"a":2}',
        False,
    ),
    (
        {"type": "object", "enum": [{"a": 1}], "properties": {"a": {"type": "integer"}}},
        '{"a":1}',
        True,
    ),
    (
        {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "minItems": 1,
        },
        '[["é"]]',
        True,
    ),
]


@pytest.mark.parametrize("chunk_size", [None, 1, 2])
@pytest.mark.parametrize("schema,document,expected", CASES)
def test_schema_validity_across_token_boundaries(schema, document, expected, chunk_size):
    assert accepts(schema, document, chunk_size) is expected
    if expected:
        Draft202012Validator(schema).validate(json.loads(document))
        _rust.validate_json_output(json.dumps(schema), document)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "integer", "multipleOf": 2},
        {"type": "object", "properties": {"age": {"type": "integer", "multipleOf": 2}}},
        {"type": "array", "items": {"type": "number", "maximum": 10}},
        {"type": ["integer", "number"], "minimum": 1},
        {"type": "string", "minimum": 1},
        {"minimum": 1},
        {"type": "integer", "minimum": 1.5},
        {"type": "integer", "minimum": "1"},
        {"type": "integer", "minimum": None},
        {"type": "integer", "exclusiveMinimum": True},
        {"type": "integer", "maximum": 2**63},
        {"type": "integer", "minimum": -(2**63) - 1},
        {"type": "integer", "minimum": 5, "maximum": 4},
        {"type": "integer", "exclusiveMinimum": 4, "maximum": 4},
        {"type": "integer", "exclusiveMinimum": 4, "exclusiveMaximum": 5},
        {"type": "integer", "minimum": 5, "enum": [1, 2]},
        {"type": "integer", "maximum": 5, "const": 6},
        {"$schema": "http://json-schema.org/draft-04/schema#", "type": "null"},
        {"$schema": "https://example.invalid/schema", "type": "null"},
        {"$schema": 1, "type": "null"},
        {"type": "array", "items": {"$schema": "https://json-schema.org/draft/2020-12/schema"}},
        {"type": "string", "format": "uri"},
        {"type": "string", "format": "regex"},
        {"type": "string", "format": "DATE"},
        {"type": "string", "format": 1},
        {"type": "integer", "format": "int64"},
        {"type": "integer", "format": "date"},
        {"format": "date"},
        {"type": "string", "format": "date", "maxLength": 9},
        {"type": "string", "format": "uuid", "minLength": 37},
        {"type": "string", "format": "time", "pattern": r"^\d\d:\d\d:\d\d$"},
        {"type": "string", "format": "date", "const": "2023-02-29"},
        {"anyOf": []},
        {"anyOf": {"type": "string"}},
        {"anyOf": [{"type": "string"}, True]},
        {"anyOf": [{"type": "string"}, {"type": "integer", "multipleOf": 2}]},
        {"anyOf": [{"type": "string"}], "type": "string"},
        {"anyOf": [{"type": "string"}], "enum": ["a"]},
        {"anyOf": [{"type": "string"}], "const": "a"},
        {"oneOf": []},
        {"oneOf": {"type": "string"}},
        {"oneOf": [{"type": "string"}, True]},
        {"oneOf": [{"type": "string"}], "type": "string"},
        {"oneOf": [{"type": "string"}], "anyOf": [{"type": "string"}]},
        {"allOf": [{"type": "string"}]},
        {"type": "string", "discriminator": {"propertyName": "kind"}},
        {"oneOf": [{"type": "null"}], "discriminator": {"propertyName": "kind"}},
        {"oneOf": [{"type": "object"}], "discriminator": {"propertyName": "kind"}},
        {"oneOf": [{"type": ["object", "null"], "properties": {"kind": {"const": "a"}}}],
         "discriminator": {"propertyName": "kind"}},
        {"oneOf": [{"type": "object", "properties": {"kind": {"const": "a"}}}], "discriminator": "kind"},
        {"oneOf": [{"type": "object", "properties": {"kind": {"const": "a"}}}], "discriminator": {}},
        {"oneOf": [{"type": "object", "properties": {"kind": {"const": "a"}}}],
         "discriminator": {"propertyName": "kind", "required": True}},
        {"oneOf": [{"type": "object", "properties": {"kind": {"const": "a"}}, "required": "kind"}],
         "discriminator": {"propertyName": "kind"}},
        {"const": 1, "type": "string"},
        {"const": 1, "enum": [2, 3]},
        {"const": 1, "enum": []},
        {"const": "long", "type": "string", "maxLength": 1},
        {"$ref": "https://example.invalid/schema"},
        {"$ref": "#"},
        {"$ref": 1},
        {"$ref": "#/$defs/A"},
        {"$ref": "#/$defs/B", "$defs": {"A": {"type": "string"}}},
        {"$ref": "#/$defs/A/properties/x",
         "$defs": {"A": {"type": "object", "properties": {"x": {"type": "string"}}}}},
        {"$ref": "#/$defs/A%42", "$defs": {"A%42": {"type": "string"}}},
        {"$ref": "#/$defs/A", "type": "string", "$defs": {"A": {"type": "string"}}},
        {"$ref": "#/$defs/A", "$defs": {"A": {"type": "integer", "multipleOf": 2}}},
        {"$ref": "#/$defs/A", "$defs": {"A": True}},
        {"$ref": "#/$defs/A", "$defs": {"A": {"$ref": "#/$defs/A"}}},
        {"$ref": "#/$defs/A", "$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/B"}},
                                        "B": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/A"}]}}},
        {"type": "string", "$defs": []},
        {"type": "array", "items": {"type": "string", "$defs": {}}},
        {"type": "object", "properties": {"x": {"$ref": "#/$defs/A", "maxLength": 1}},
         "$defs": {"A": {"type": "string"}}},
        {"type": "typo"},
        {"type": []},
        {"type": ["string", "string"]},
        {"type": "object", "properties": []},
        {"type": "object", "required": ["undeclared"]},
        {"type": "object", "required": "name"},
        {"type": "object", "additionalProperties": {"type": "integer"}},
        {"type": "array", "items": []},
        {"type": "array", "minItems": 2, "maxItems": 1},
        {"type": "string", "minLength": -1},
        {"type": "string", "maxLength": 1.5},
        {"type": "string", "pattern": "["},
        {"type": "object", "properties": {"x": {"type": "string", "pattern": "["}}},
        {"type": "string", "pattern": "(?=x)"},
        {"type": "string", "pattern": r"\p{L}"},
        {"type": "string", "pattern": "[a-z&&[^x]]"},
        {"type": "string", "pattern": "a$b"},
        {"type": "array", "items": {"type": "string", "pattern": "$x"}},
        {"type": "string", "pattern": "^[0-9]{5}$", "maxLength": 3},
        {"type": "string", "pattern": "^[A-Z]{3}$", "minLength": 5},
        {"type": "string", "pattern": "^é{2}$", "minLength": 3},
        {"type": "string", "pattern": "^(A|BBBB)$", "minLength": 2, "maxLength": 3},
        {"type": "array", "items": {"type": "string", "pattern": "^A?$", "minLength": 2}},
        {"minLength": 2},
        {"enum": []},
        {"enum": [1, 1]},
        {"type": "integer", "enum": ["x"]},
        {"type": "string", "maxLength": 1, "enum": ["long"]},
        True,
        [],
    ],
)
def test_unsupported_or_malformed_schemas_fail_before_generation(schema):
    raw = json.dumps(schema)
    with pytest.raises(ValueError):
        _rust.validate_json_schema(raw)
    with pytest.raises(ValueError):
        _rust.GrammarConstraint([b"x"]).compile_json_schema(raw)


ADDRESS = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{2}$"}},
    "required": ["city"],
    "additionalProperties": False,
}
PERSON = {
    "type": "object",
    "properties": {
        "home": {"$ref": "#/$defs/Address", "description": "Where they live"},
        "work": {"anyOf": [{"$ref": "#/$defs/Address"}, {"type": "null"}], "default": None},
        "kind": {"const": "person", "type": "string"},
    },
    "required": ["home", "kind"],
    "additionalProperties": False,
    "$defs": {"Address": ADDRESS},
}
CAT = {"type": "object", "properties": {"kind": {"const": "cat"}, "name": {"type": "string"},
       "lives": {"type": "integer", "maximum": 9}}, "required": ["kind", "lives"]}
DOG = {"type": "object", "properties": {"kind": {"const": "dog"}, "name": {"type": "string"},
       "tricks": {"type": "array", "items": {"type": "string"}}}, "required": ["kind"]}
PETS = [{"kind": "cat", "lives": 9}, {"lives": 1, "name": "é", "kind": "cat"}, {"kind": "dog"},
        {"name": "Rex", "tricks": ["sit", ""], "kind": "dog"}, {"kind": "cat"}, {"kind": "dog", "lives": "x"},
        {"kind": "cat", "lives": 10}, {"kind": "cat", "lives": 1, "tricks": []}, {"kind": "cow"}, {}, None,
        {"kind": "dog", "tricks": [1]}]
# Onyx generates only declared properties, so they are closed where values have others.
CLOSED = [{**CAT, "additionalProperties": False}, {**DOG, "additionalProperties": False}]
COMPOSED = [
    # One schema, and JSON values to try against it.
    (PERSON, [
        {"home": {"city": "Oslo"}, "kind": "person"},
        {"home": {"city": "Oslo", "zip": "12"}, "work": None, "kind": "person"},
        {"kind": "person", "work": {"city": "é", "zip": "34"}, "home": {"city": ""}},
        {"home": {"city": "Oslo", "zip": "1"}, "kind": "person"},
        {"home": {"zip": "12"}, "kind": "person"},
        {"home": None, "kind": "person"},
        {"home": {"city": "Oslo"}, "work": {}, "kind": "person"},
        {"home": {"city": "Oslo"}, "work": "Oslo", "kind": "person"},
        {"home": {"city": "Oslo"}, "kind": "robot"},
        {"home": {"city": "Oslo"}},
        {},
    ]),
    ({"const": None}, [None, 0, False, "", "null"]),
    ({"const": "a"}, ["a", "ab", "", 1]),
    ({"const": 12}, [12, 1, 123, "12"]),
    ({"const": {"a": [1, None]}}, [{"a": [1, None]}, {"a": [1]}, {}]),
    ({"const": 2, "enum": [1, 2]}, [1, 2, 3]),
    ({"anyOf": [{"type": "string"}]}, ["", "a", 1, None]),
    ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, [0, -12, 1.5, None, "1", True]),
    ({"anyOf": [{"type": "integer"}, {"type": "number"}]}, [1, -2, 2.25, "1", None]),
    ({"anyOf": [{"type": "number"}, {"type": "integer"}, {"type": "string"}]}, [1, 2.25, "x", None]),
    ({"anyOf": [{"type": ["integer", "string"]}, {"type": ["null", "number"]}]}, [1, 2.5, "x", None, True]),
    ({"anyOf": [{"type": "boolean"}, {"type": ["boolean", "null"]}]}, [True, False, None, 1]),
    ({"anyOf": [{"type": "array", "items": {"type": "integer"}, "maxItems": 2}, {"type": "integer"}]},
     [[], [1], [1, 2], [1, 2, 3], 1, ["a"], "a"]),
    ({"anyOf": [{"const": "a"}, {"const": "ab"}, {"const": 1}, {"enum": [12, "b"]}]},
     ["a", "ab", "b", "abc", 1, 12, 2, 123, None]),
    ({"anyOf": [{"type": "string", "enum": ["a", 1]}, {"type": "integer"}]}, ["a", 1, 2, "b"]),
    ({"anyOf": [{"anyOf": [{"type": "string", "maxLength": 1}, {"type": "null"}]}, {"type": "boolean"}]},
     ["", "a", "ab", None, True, 1]),
    ({"type": "array", "items": {"anyOf": [{"$ref": "#/definitions/n"}, {"const": "x"}]},
      "definitions": {"n": {"type": "integer"}}}, [[], [1, "x", 2], ["y"], [None]]),
    ({"$ref": "#/$defs/Outer", "$defs": {
        "Outer": {"type": "object", "properties": {"in": {"$ref": "#/$defs/Inner"}}, "required": ["in"]},
        "Inner": {"enum": ["p", "q"]}}}, [{"in": "p"}, {"in": "q"}, {"in": "r"}, {}, "p"]),
    ({"$ref": "#/$defs/a~1b~0c", "$defs": {"a/b~c": {"type": "null"}}}, [None, 1]),
    # Keyword names are ordinary property names and enum data where they appear as such.
    ({"type": "object", "properties": {
        "$ref": {"type": "integer"}, "const": {"type": "null"}, "anyOf": {"type": "boolean"},
        "$defs": {"enum": [{"$ref": "#/nowhere"}]}}, "additionalProperties": False},
     [{"$ref": 1}, {"const": None}, {"anyOf": True}, {"$defs": {"$ref": "#/nowhere"}}, {"$ref": "x"},
      {"$defs": {}}]),
    ({"type": "integer", "minimum": 18, "maximum": 120}, [17, 18, 99, 120, 121, 1, 1000, -18, 0]),
    ({"type": "integer", "exclusiveMinimum": -3, "exclusiveMaximum": 3}, [-3, -2, 0, 2, 3, 20]),
    ({"type": "integer", "minimum": 2, "exclusiveMinimum": 4, "maximum": 9, "exclusiveMaximum": 7},
     [2, 4, 5, 6, 7, 9]),
    ({"type": ["integer", "null"], "minimum": 0}, [0, 7, 10**30, -1, -(10**30), None, "1"]),
    ({"type": "integer", "maximum": -5}, [-5, -50, -(10**30), -4, 0, 5]),
    # Zod's z.int() bounds, and the widest bounds accepted.
    ({"type": "integer", "minimum": -(2**53) + 1, "maximum": 2**53 - 1},
     [0, 2**53 - 1, 2**53, -(2**53) + 1, -(2**53), 10**15, 10**16]),
    ({"type": "integer", "minimum": -(2**63), "maximum": 2**63 - 1},
     [2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 10**40, -(10**40)]),
    ({"type": "integer", "minimum": 2, "enum": [1, 2, 30]}, [1, 2, 30, 3]),
    ({"anyOf": [{"type": "integer", "minimum": 1, "maximum": 5}, {"type": "null"}]},
     [1, 5, 6, 0, 15, None]),
    ({"anyOf": [{"type": "integer", "minimum": 0, "maximum": 5}, {"type": "integer", "maximum": -8}]},
     [0, 5, 6, -8, -80, -7, 51]),
    ({"anyOf": [{"type": "integer", "minimum": 5}, {"type": "integer"}]}, [1, 5, -5, 1.5]),
    ({"anyOf": [{"type": "integer", "minimum": 5}, {"type": "integer"}, {"type": "number"}]},
     [1, 5, -5, 1.5, "1"]),
    ({"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "array",
      "items": {"$ref": "#/$defs/Stars"}, "$defs": {"Stars": {"type": "integer", "minimum": 1, "maximum": 5}}},
     [[], [1, 5], [0], [6], [1, 12]]),
    # Branches that start the same way are told apart by what follows.
    ({"anyOf": CLOSED}, PETS),
    ({"oneOf": CLOSED}, PETS),
    ({"type": "array", "items": {"anyOf": [*CLOSED, {"type": "null"}]}},
     [[], PETS[:4], [None, *PETS[2:4], None], *([pet] for pet in PETS)]),
    ({"anyOf": [{"enum": ["auto", 1]}, {"type": "string", "pattern": "^[0-9]+px$"}]},
     ["auto", "1px", "12px", "aut", "autos", "px", 1, 2]),
    ({"anyOf": [{"const": "auto"}, {"type": "string"}]}, ["auto", "au", "", "autos", "x", 1]),
    ({"anyOf": [{"type": "string", "maxLength": 1}, {"type": "string", "minLength": 3}]},
     ["", "a", "ab", "abc", "abcd", 1]),
    ({"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "array", "items": {"type": "string"}}]},
     [[], [1, 2], ["a", "b"], [1, "b"], ["a", 2], [None]]),
    ({"type": "array", "items": {"anyOf": [{"type": "array", "items": {"type": "integer"}, "maxItems": 1},
                                           {"type": "array", "items": {"type": ["integer", "null"]}, "minItems": 2}]}},
     [[], [[]], [[1], [1, None], []], [[None]], [[1, 2, None]]]),
    ({"anyOf": [{"type": "integer", "maximum": 15}, {"type": "integer", "minimum": 20}]},
     [-3, 1, 15, 16, 19, 20, 161, 2]),
    ({"anyOf": [{"type": "integer", "minimum": 20}, {"const": 5}, {"enum": [5, 51, 3]}]},
     [5, 51, 3, 20, 500, 4, 35, "5"]),
    ({"anyOf": [{"const": 1}, {"type": "number", "description": "any"}]}, [1, 12, 1.5, -1, "1"]),
    ({"anyOf": [{"type": "string"}, {"type": "array", "items": {}}]}, ["a", [1, [None]], {}, 1]),
    ({"anyOf": [{"type": "object", "properties": {"v": {"anyOf": CLOSED}}, "required": ["v"]},
                {"type": "object", "properties": {"v": {"anyOf": [CLOSED[0], {"type": "string"}]},
                                                  "w": {"type": "null"}}, "required": ["w"],
                 "additionalProperties": False}]},
     [{"v": pet} for pet in PETS] + [{"w": None}, {"v": PETS[0], "w": None}, {"v": "x", "w": None},
                                     {"v": "x"}, {"w": None, "v": 1}]),
    ({"oneOf": [{"type": "string"}, {"type": "null"}, {"enum": [1, 2]}]}, ["", None, 1, 2, 3, []]),
    ({"oneOf": [{"oneOf": CLOSED}, {"anyOf": [{"type": "boolean"}, {"type": "null"}]}]}, [*PETS, True]),
    ({"oneOf": [{"type": "integer", "maximum": 5}, {"type": "integer", "exclusiveMinimum": 5}, {"const": "x"}]},
     [5, 6, -1, 50, "x", 5.5]),
    # A definition nothing refers to imposes nothing.
    ({"type": "null", "$defs": {"Unused": {"not": {}}}}, [None, 1]),
]


@pytest.mark.parametrize("chunk_size", [None, 1, 2])
@pytest.mark.parametrize("schema,values", COMPOSED)
def test_references_constants_and_alternatives_agree_with_independent_validator(
        schema, values, chunk_size):
    validator = Draft202012Validator(schema)
    outcomes = set()
    for value in values:
        document = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        expected = validator.is_valid(value)
        outcomes.add(expected)
        assert accepts(schema, document, chunk_size) is expected, value
        if expected:
            assert json.loads(_rust.validate_json_output(json.dumps(schema), document)) == value
        else:
            with pytest.raises(ValueError, match="does not satisfy"):
                _rust.validate_json_output(json.dumps(schema), document)
    assert outcomes == {True, False}


@pytest.mark.parametrize("schema", [schema for schema, _ in COMPOSED])
def test_references_constants_and_alternatives_never_strand_generation(schema):
    """Random choices always have a next byte until the document is complete and valid."""
    vocabulary = [bytes([byte]) for byte in range(0x20, 0x7f)]
    constraint = _rust.GrammarConstraint(vocabulary)
    constraint.compile_json_schema(json.dumps(schema))
    validator = Draft202012Validator(schema)
    rng = random.Random(7)
    completed = 0
    for _ in range(40):
        state = constraint.init_state()
        output = b""
        try:
            for _ in range(400):
                if constraint.is_match_state(state):
                    validator.validate(json.loads(output))
                    completed += 1
                    if rng.random() < 0.5:
                        break
                valid = [token for token in constraint.get_valid_token_ids(state)
                         if vocabulary[token] != b" "]
                if not valid:
                    assert constraint.is_match_state(state), output
                    break
                # Prefer closing so open strings, numbers, and containers end.
                closing = [token for token in valid if vocabulary[token] in (b'"', b"}", b"]")]
                token = rng.choice(closing if closing and rng.random() < 0.6 else valid)
                following = constraint.advance_state(state, token)
                constraint.release_state(state)
                state = following
                output += vocabulary[token]
        finally:
            constraint.release_state(state)
    assert completed >= 20


RANGES = [(0, 0), (1, 5), (0, 9), (18, 120), (-5, 5), (-120, -18), (-1, 0), (0, 1), (99, 101),
          (-101, 99), (7, 300), (250, 255), (-999, 999), (10, 10), (-10, -10), (101, 109)]


@pytest.mark.parametrize("in_list", [False, True])
@pytest.mark.parametrize("minimum,maximum", RANGES)
def test_range_prefixes_match_a_list_of_every_number(minimum, maximum, in_list):
    """Each typed prefix allows exactly the next characters that some number in range needs."""
    words = {str(value) for value in range(minimum, maximum + 1)}
    if minimum < 0 <= maximum:
        words.add("-0")  # Valid JSON for zero, offered only beside other negative numbers.
    vocabulary = [character.encode() for character in "0123456789-[]"]
    constraint = _rust.GrammarConstraint(vocabulary)
    schema = {"type": "integer", "minimum": minimum, "maximum": maximum}
    constraint.compile_json_schema(json.dumps(
        {"type": "array", "items": schema, "minItems": 1} if in_list else schema))
    prefixes = {word[:length] for word in words for length in range(len(word) + 1)}
    for prefix in prefixes:
        state = constraint.init_state()
        try:
            for character in "[" * in_list + prefix:
                token = vocabulary.index(character.encode())
                assert token in constraint.get_valid_token_ids(state), prefix
                previous = state
                state = constraint.advance_state(state, token)
                constraint.release_state(previous)
            allowed = {vocabulary[token].decode() for token in constraint.get_valid_token_ids(state)}
            assert allowed - {"]"} == {character for character in "0123456789-"
                                       if prefix + character in prefixes}, prefix
            # A lone number ends by itself; one in a list can end at the bracket.
            complete = "]" in allowed if in_list else constraint.is_match_state(state)
            assert complete == (prefix in words), prefix
        finally:
            constraint.release_state(state)


@pytest.mark.parametrize("schema,word", [
    ({"minimum": 18}, lambda value: value >= 18),
    ({"minimum": -7}, lambda value: value >= -7),
    ({"maximum": 250}, lambda value: value <= 250),
    ({"maximum": -31}, lambda value: value <= -31),
    ({"exclusiveMinimum": 0}, lambda value: value > 0),
    ({"exclusiveMaximum": 0}, lambda value: value < 0),
])
def test_one_sided_range_prefixes_match_a_list_of_numbers(schema, word):
    # Two more digits than any bound decide every prefix of up to three characters.
    words = {str(value) for value in range(-99_999, 100_000) if word(value)}
    prefixes = {item[:length] for item in words for length in range(min(len(item), 5) + 1)}
    constraint = _rust.GrammarConstraint([character.encode() for character in "0123456789-"])
    constraint.compile_json_schema(json.dumps({"type": "integer", **schema}))
    for prefix in (item for item in prefixes if len(item) <= 2):
        state = constraint.init_state()
        try:
            for character in prefix:
                previous = state
                state = constraint.advance_state(state, "0123456789-".index(character))
                constraint.release_state(previous)
            allowed = {"0123456789-"[token] for token in constraint.get_valid_token_ids(state)}
            allowed -= {"0"} if prefix == "-" else set()  # -0 is zero, and not in the list.
            assert allowed == {character for character in "0123456789-"
                               if prefix + character in prefixes}, prefix
        finally:
            constraint.release_state(state)


@pytest.mark.parametrize("document,expected", [
    ("5", True), ("5.0", True), ("50e-1", True), ("0.5e1", True), ("1e1", True), ("10.00", True),
    ("4", False), ("11", False), ("11.0", False), ("1e2", False), ("-5", False), ("-0", False),
    ("0e99999999999999999999", False), ("1e99999999999999999999", False),
    ("-1e99999999999999999999", False), ("9" * 60, False), ("5" + "0" * 60 + "e-60", True),
])
def test_range_validation_uses_the_exact_value_of_any_spelling(document, expected):
    schema = '{"type":"integer","minimum":5,"maximum":10}'
    if expected:
        _rust.validate_json_output(schema, document)
    else:
        with pytest.raises(ValueError, match="does not satisfy"):
            _rust.validate_json_output(schema, document)


@pytest.mark.parametrize("dialect", [
    "https://json-schema.org/draft/2020-12/schema", "https://json-schema.org/draft/2020-12/schema#",
    "https://json-schema.org/draft/2019-09/schema", "http://json-schema.org/draft-07/schema#",
    "http://json-schema.org/draft-07/schema",
])
def test_known_dialects_are_accepted(dialect):
    assert accepts({"$schema": dialect, "type": "integer"}, "1")


def test_pydantic_model_schemas_are_accepted():
    from enum import Enum
    from typing import Literal, Optional, Union

    from pydantic import BaseModel, Field

    class Color(str, Enum):
        red = "red"
        blue = "blue"

    class Address(BaseModel):
        street: str
        color: Color

    class Person(BaseModel):
        kind: Literal["person"]
        home: Address
        others: list[Address]
        nickname: Optional[str] = None
        score: Union[int, float, None]
        tag: Union[int, str]
        shade: Optional[Color] = None
        stars: int = Field(default=3, ge=1, le=5)
        rank: Optional[int] = Field(default=None, gt=0)

    person = Person(kind="person", home=Address(street="1 Elm", color="red"),
                    others=[Address(street="", color="blue")], score=2.5, tag="x", shade="red")
    schema = Person.model_json_schema()
    assert accepts(schema, person.model_dump_json(), 1)
    sparse = '{"kind":"person","home":{"street":"a","color":"blue"},"others":[],"score":3,"tag":7}'
    assert accepts(schema, sparse, 1)
    Person.model_validate_json(sparse)
    for wrong in (sparse.replace("blue", "green"), sparse.replace('"person"', '"robot"'),
                  sparse.replace('"tag":7', '"tag":null'), sparse.replace('"tag":7', '"tag":7,"stars":6'),
                  sparse.replace('"tag":7', '"tag":7,"rank":0')):
        assert not accepts(schema, wrong, 1)


# Each format, a parser for its values, and values that can and cannot be generated.
FORMATS = {
    "date": (date, ["0001-01-01", "2024-02-29", "2000-02-29", "9999-12-31"],
             ["0000-01-01", "2023-02-29", "1900-02-29", "2024-04-31", "2024-13-01", "2024-1-1", "20240101",
              "2024-01-01T00:00:00Z", "2024-01-0१", ""]),
    "time": (time, ["00:00:00Z", "23:59:59.123456789Z", "08:30:06.5+05:30", "12:00:00-23:59"],
             ["12:00:00", "12:00Z", "24:00:00Z", "23:59:60Z", "12:00:00z", "12:00:00+24:00", "12:00:00.Z",
              "12:00:00.1234567891Z"]),
    "date-time": (datetime, ["2024-02-29T23:59:59Z", "0001-01-01T00:00:00+23:59", "9999-12-31T23:59:59.999999999-23:59"],
                  ["2024-02-29T23:59:59", "2024-02-29 23:59:59Z", "2023-02-29T00:00:00Z", "0000-01-01T00:00:00Z",
                   "2016-12-31T23:59:60Z", "2024-02-29t00:00:00Z", "2024-02-29"]),
    "duration": (timedelta, ["P1Y2M3DT4H5M6S", "PT0S", "P2W", "PT36H", "P999999Y999999M999999DT999999H999999M99999999S"],
                 ["P", "PT", "P1DT", "P1Y2D", "PT1H2S", "P1W2D", "PT0.5S", "-P1D", "P1234567D", "PT123456789S"]),
    "email": (EmailStr, ["a@b.co", "o'brien+news/2@mail.example.co.uk", "x" * 64 + "@test.example.com", "a.local@a--b.org"],
              ["a", "@b.co", "a@", "a@b", "a@b.1", ".a@b.co", "a..b@b.co", "a b@b.co", "a@-b.co", "a@b_c.co", "é@b.co",
               '"a b"@b.co', "a@[127.0.0.1]", "a@corp.local", "a@localhost", "a@app.TEST", "a@xn--x.co", "a@ab--cd.co",
               "x" * 65 + "@b.co", "a@" + "b" * 64 + ".co"]),
    "hostname": (idna.encode, ["localhost", "db-01.example.com", "10.0.0.1", "a--b", ".".join(["x" * 63] * 3 + ["y" * 61])],
                 ["", "a.", ".a", "a..b", "-a", "a-", "a_b", "xn--x", "a.ab--c", "x" * 64, "é.com",
                  ".".join(["x" * 63] * 3 + ["y" * 62])]),
    "ipv4": (IPv4Address, ["0.0.0.0", "192.168.10.1", "255.255.255.255"],
             ["1.2.3", "1.2.3.4.5", "256.1.1.1", "01.2.3.4", "1.2.3.4/8", ""]),
    "ipv6": (IPv6Address, ["::", "::1", "2001:DB8::ff00:42:8329", "1:2:3:4:5:6:7:8", "1:2:3:4:5:6:7::", "::ffff:10.0.0.1"],
             [":", "1::2::3", "1:2:3:4:5:6:7", "1:2:3:4::5:6:7:8", "12345::", "fe80::1%eth0", "::1.2.3.256", "1.2.3.4"]),
    "uuid": (UUID, ["2eb8aa08-aa98-11ea-b4aa-73b441d16380", "2EB8AA08-AA98-11EA-B4AA-73B441D16380"],
             ["2eb8aa08aa9811eab4aa73b441d16380", "2eb8aa08-aa98-11ea-b4aa-73b441d1638g", "{2eb8aa08-aa98-11ea-b4aa-73b441d16380}"]),
}


def parser(name):
    kind = FORMATS[name][0]
    return kind if kind is idna.encode else TypeAdapter(kind).validate_python


@pytest.mark.parametrize("chunk_size", [None, 1, 3])
@pytest.mark.parametrize("name", FORMATS)
def test_formats_are_enforced(name, chunk_size):
    _, good, bad = FORMATS[name]
    schema = {"type": ["string", "null"], "format": name}
    checker = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    for text in good:
        assert accepts(schema, json.dumps(text), chunk_size), text
        checker.validate(text)
        parser(name)(text)
    for text in bad:
        assert not accepts(schema, json.dumps(text, ensure_ascii=False), chunk_size), text
    assert accepts(schema, "null", chunk_size)
    assert not accepts(schema, "0", chunk_size)


# Steers random choices towards the edges of the formats. The escapes at the end should never be among the choices.
EDGES = ["0000", "0001", "9999", "02-29", "-02-", "-31", "24", ":60", "23:59:59", ".999999999", "+23:59", "z", "Z", "t", "T",
         "P", "PT", "999999", "99999999", "@", ".", "-", "--", "xn--", "local", "localhost", "test", "ARPA", "onion", "invalid",
         "a" * 20, "b" * 60, '"', "[", "::", ":", "ffff", "1.2.3.4", "255", "256", "FFFFFFFF", r"\u0031", r"\u002e"]


def random_documents(schema, count, seed):
    """Documents written by random choices, each of which must leave a way to finish."""
    vocabulary = [token.encode() for token in dict.fromkeys([chr(code) for code in range(0x21, 0x7f)] + EDGES)]
    quote = vocabulary.index(b'"')
    constraint = _rust.GrammarConstraint(vocabulary)
    constraint.compile_json_schema(json.dumps(schema))
    rng = random.Random(seed)
    for _ in range(count):
        state, output = constraint.init_state(), b""
        edges, close = rng.random(), rng.random() ** 2
        while not constraint.is_match_state(state):
            valid = constraint.get_valid_token_ids(state)
            assert valid, output
            longer = [token for token in valid if len(vocabulary[token]) > 1]
            if output and quote in valid and rng.random() < close:
                token = quote
            else:
                token = rng.choice(longer if longer and rng.random() < edges else valid)
            previous, state = state, constraint.advance_state(state, token)
            constraint.release_state(previous)
            output += vocabulary[token]
        constraint.release_state(state)
        yield output.decode()


@pytest.mark.parametrize("name", FORMATS)
def test_generated_formats_always_parse(name):
    schema = {"type": "string", "format": name}
    checker = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    parse, seen = parser(name), set()
    for document in random_documents(schema, 250, seed=13):
        text = json.loads(document)
        assert "\\u" not in document
        parse(text)
        checker.validate(text)
        seen.add(text)
    assert len(seen) > 100


def test_pydantic_models_with_formats_are_accepted():
    from typing import Annotated, Optional, Union

    from pydantic import BaseModel, Field

    class Booking(BaseModel):
        id: UUID
        day: date
        made: datetime
        opens: time
        lasts: timedelta
        contact: Annotated[EmailStr, Field(max_length=30)]
        server: IPv4Address
        backup: Optional[IPv6Address] = None
        changed: list[Union[date, datetime]] = []

    schema = Booking.model_json_schema()
    good = ('{"id":"2eb8aa08-aa98-11ea-b4aa-73b441d16380","day":"2024-02-29","made":"2024-02-01T09:30:00.5+01:00",'
            '"opens":"08:00:00Z","lasts":"PT1H30M","contact":"ann@example.com","server":"10.0.0.7",'
            '"backup":"2001:db8::7","changed":["2024-02-02","2024-02-03T10:00:00Z"]}')
    booking = Booking.model_validate_json(good)
    assert (booking.day, booking.lasts, booking.server) == (date(2024, 2, 29), timedelta(minutes=90), IPv4Address("10.0.0.7"))
    for document in (good, good.replace('"2001:db8::7"', "null"), booking.model_dump_json()):
        assert accepts(schema, document, 1)
        assert accepts(schema, document)
    for old, new in (("2024-02-29", "2023-02-29"), ("16380", "1638"), (".5+01:00", ""), ("08:00:00Z", "08:00:00"),
                     ("PT1H30M", "90 minutes"), ("ann@example.com", "ann@example"), ("ann@", "ann.of.a.longer.name@"),
                     ("10.0.0.7", "10.0.0.700"), ("db8::7", "db8::7::"), ("2024-02-02", "02/02/2024")):
        assert good.count(old) == 1
        assert not accepts(schema, good.replace(old, new), 1), new
    for document in random_documents(schema, 40, seed=17):
        Booking.model_validate_json(document)
        Booking.model_validate_json(document, strict=True)


def test_unsupported_formats_name_the_supported_ones():
    from pydantic import UUID4, HttpUrl

    for kind, name in ((HttpUrl, "uri"), (bytes, "binary"), (UUID4, "uuid4")):
        schema = {"type": "object", "properties": {"x": TypeAdapter(kind).json_schema()}}
        with pytest.raises(ValueError, match=(
                rf"\$\.properties\[\"x\"\]: unsupported format '{name}'; supported formats are "
                "date, time, date-time, duration, email, hostname, ipv4, ipv6, uuid")):
            _rust.validate_json_schema(json.dumps(schema))


@pytest.mark.parametrize("schema,good,bad", [
    # Zod writes a pattern beside each format. These are z.uuid(), z.email() and z.iso.datetime().
    ({"format": "uuid", "pattern": "^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}"
      "|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$"},
     ["2eb8aa08-aa98-11ea-b4aa-73b441d16380", "00000000-0000-0000-0000-000000000000"],
     ["2eb8aa08-aa98-91ea-b4aa-73b441d16380", "00000000-0000-0000-0000-000000000001"]),
    ({"format": "email", "pattern": r"^(?:[A-Za-z0-9_'+\-]+\.)*[A-Za-z0-9_'+\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\-]*\.)+[A-Za-z]{2,}$"},
     ["ann.lee+x@example.com"], ["ann/lee@example.com", "ann@example.c", "ann@example.test", "ann@example-.com"]),
    ({"format": "date-time", "pattern": r"^(?:(?:\d\d[2468][048]|\d\d[13579][26]|\d\d0[48]|[02468][048]00|[13579][26]00)-02-29"
      r"|\d{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12]\d|3[01])|(?:0[469]|11)-(?:0[1-9]|[12]\d|30)|(?:02)-(?:0[1-9]|1\d|2[0-8])))"
      r"T(?:(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?(?:Z))$"},
     ["2024-02-29T10:00:00.25Z"], ["2024-02-29T10:00:00+01:00", "0000-02-29T10:00:00Z", "2024-02-29T10:00:00.1234567891Z"]),
    ({"format": "date", "pattern": "^20[0-4]"}, ["2049-12-31"], ["1999-12-31", "2050-01-01"]),
    ({"format": "hostname", "pattern": r"\.example\.com$", "minLength": 14, "maxLength": 15}, ["ab.example.com", "a-b.example.com"],
     ["a.example.com", "abcd.example.com", "ab.example.org", "-b.example.com"]),
    ({"format": "ipv4", "minLength": 15}, ["255.255.255.255", "100.100.100.100"], ["100.100.100.10"]),
])
def test_formats_combine_with_patterns_and_lengths(schema, good, bad):
    schema = {"type": "string", **schema}
    for chunk_size in (None, 1, 2):
        for text in good:
            assert accepts(schema, json.dumps(text), chunk_size), text
        for text in bad:
            assert not accepts(schema, json.dumps(text), chunk_size), text
    for text in good:
        Draft202012Validator(schema).validate(text)
    for document in random_documents(schema, 60, seed=19):
        parser(schema["format"])(json.loads(document))
        Draft202012Validator(schema).validate(json.loads(document))


def test_listed_values_only_have_to_follow_the_standard():
    schema = {"type": "string", "format": "email", "enum": ["root@localhost", "a@b.co", "nobody"]}
    assert accepts(schema, '"root@localhost"', 1)
    assert accepts(schema, '"a@b.co"', 1)
    assert not accepts(schema, '"nobody"', 1)
    _rust.validate_json_output(json.dumps({"type": "string", "format": "hostname"}), '"xn--bcher-kva.example"')
    with pytest.raises(ValueError, match="does not satisfy"):
        _rust.validate_json_output(json.dumps({"type": "string", "format": "hostname"}), '"a_b"')


def test_pydantic_unions_of_models_are_accepted():
    from typing import Annotated, Literal, Union

    from pydantic import BaseModel, Field

    class Email(BaseModel):
        action: Literal["email"]
        to: str
        body: str

    class Wait(BaseModel):
        action: Literal["wait"] = "wait"
        minutes: int = Field(ge=1, le=60)

    class Stop(BaseModel):
        action: Literal["stop", "quit"] = "stop"
        minutes: int = 0

    class Square(BaseModel):
        shape: Literal["square"]
        side: float

    class Circle(BaseModel):
        shape: Literal["circle"]
        radius: float

    Shape = Annotated[Union[Square, Circle], Field(discriminator="shape")]

    class Plan(BaseModel):
        steps: list[Annotated[Union[Email, Wait, Stop], Field(discriminator="action")]]
        fallback: Union[Wait, Email, str, None] = None
        size: Union[Literal["auto"], int, str]
        ids: Union[list[int], list[str]]
        mark: Shape

    schema = Plan.model_json_schema()
    good = ('{"steps":[{"action":"email","to":"a","body":""},{"minutes":5,"action":"wait"},{"action":"quit"}],'
            '"fallback":{"to":"b","body":"c","action":"email"},"size":"auto","ids":["x"],'
            '"mark":{"radius":1.5,"shape":"circle"}}')
    Plan.model_validate_json(good)
    Draft202012Validator(schema).validate(json.loads(good))
    for document in (good, good.replace('"auto"', '"autos"'), good.replace('"auto"', "7"),
                     good.replace('["x"]', "[1,2]"), good.replace('"action":"email"}', '"action":"email"}')):
        Plan.model_validate_json(document)
        assert accepts(schema, document, 1)
        assert accepts(schema, document)
    for wrong in (good.replace('"minutes":5', '"minutes":61'), good.replace('["x"]', '["x",1]'),
                  good.replace('"quit"', '"halt"'), good.replace('"radius"', '"side"'),
                  good.replace('"action":"email","to":"a",', '"action":"wait","to":"a",')):
        assert wrong != good
        assert not accepts(schema, wrong, 1)

    # Pydantic leaves a tag with a default out of "required", yet refuses objects
    # without it. The schema's oneOf would take this one as a Stop.
    untagged = good.replace('{"action":"quit"}', '{"minutes":0}')
    with pytest.raises(ValueError):
        Plan.model_validate_json(untagged)
    assert not accepts(schema, untagged, 1)


def allowed_after(constraint, tokens):
    """The tokens a constraint allows after these, or none if it refuses one of them."""
    state = constraint.init_state()
    try:
        for token in tokens:
            if token not in constraint.get_valid_token_ids(state):
                return set(), False
            previous = state
            state = constraint.advance_state(state, token)
            constraint.release_state(previous)
        return set(constraint.get_valid_token_ids(state)), constraint.is_match_state(state)
    finally:
        constraint.release_state(state)


A_OR_B = {"type": "object", "properties": {"k": {"enum": ["a", "b"]}, "v": {"type": "integer"}}, "required": ["v"]}
B_OR_C = {"type": "object", "properties": {"k": {"enum": ["b", "c"]}, "v": {"type": ["string", "integer"]}},
          "required": ["k"]}
BRANCHES = [
    (A_OR_B, B_OR_C),
    (A_OR_B, B_OR_C, {"type": "object"}, {"type": "array", "items": A_OR_B}),
    ({"type": "array", "items": A_OR_B, "minItems": 1}, {"type": "array", "items": B_OR_C, "maxItems": 2}),
    ({"type": "string", "pattern": "^a+b?$"}, {"type": "string", "minLength": 2}, {"enum": ["a", "aab", 1]}),
    ({"type": "integer", "minimum": 12}, {"type": "number"}, {"enum": [1, 12, 120]}),
    ({"type": "integer", "minimum": -3, "maximum": 12}, {"type": "integer", "minimum": 110}, {"const": 13}),
    ({"anyOf": [A_OR_B, {"type": "string"}]}, {"anyOf": [B_OR_C, {"type": "null"}]}, {}),
    ({"type": ["array", "null"], "items": {"type": ["integer", "null"]}},
     {"type": "array", "items": {"type": "array", "items": {"const": 1}}}),
    ({"type": "string", "format": "date"}, {"type": "string", "format": "ipv4"},
     {"type": "string", "format": "hostname", "maxLength": 6}),
]


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("branches", BRANCHES)
def test_union_allows_exactly_what_its_branches_allow_one_at_a_time(branches, wrap):
    vocabulary = [bytes([byte]) for byte in b'{}[],:"abckv0123-.'] + [
        b'{"', b'":', b'"k":"', b'"v":', b'"a"', b'"b","', b'"}', b'"},{"k', b'],[', b"12", b"1,", b"null", b"[]",
        b'b"}', b'","v":1', b"}]", b"[[1]", b"1]", b",null", b'[{"k":"b"', b'"aab"',
    ]

    def compiled(schema):
        constraint = _rust.GrammarConstraint(vocabulary)
        if wrap:
            schema = {"type": "object", "properties": {"kv": schema}, "required": ["kv"]}
        constraint.compile_json_schema(json.dumps(schema))
        return constraint

    union = compiled({"anyOf": list(branches)})
    alone = [compiled(branch) for branch in branches]
    rng = random.Random(11)
    shared = 0
    for _ in range(60):
        tokens = []
        for _ in range(14):
            each = [allowed_after(constraint, tokens) for constraint in alone]
            expected = set().union(*(allowed for allowed, _ in each))
            allowed, complete = allowed_after(union, tokens)
            assert allowed == expected, b"".join(vocabulary[token] for token in tokens)
            assert complete == any(done for _, done in each)
            shared += sum(bool(allowed) for allowed, _ in each) > 1
            if not allowed:
                break
            tokens.append(rng.choice(sorted(allowed)))
    assert shared > 60


TAGGED = [{"type": "object", "properties": {"t": {"const": tag}}, "required": ["t"]} for tag in ("a", "b")]
UNTAGGED = {"type": "object", "properties": {"u": {"type": "string"}}}


@pytest.mark.parametrize("left,right,excluded", [
    (TAGGED[0], TAGGED[1], True),
    (TAGGED[0], TAGGED[0], False),
    # One branch requiring the property is enough; neither is not.
    (TAGGED[0], {**TAGGED[1], "required": []}, True),
    ({**TAGGED[0], "required": []}, {**TAGGED[1], "required": []}, False),
    # Objects may have properties a schema does not declare, unless it is closed.
    (TAGGED[0], UNTAGGED, False),
    (TAGGED[0], {**UNTAGGED, "additionalProperties": False}, True),
    ({**TAGGED[0], "additionalProperties": False}, UNTAGGED, False),
    ({**TAGGED[0], "required": []}, {**UNTAGGED, "additionalProperties": False}, False),
    ({"type": "object", "properties": {"x": TAGGED[0]}, "required": ["x"]},
     {"type": "object", "properties": {"x": TAGGED[1]}}, True),
    ({"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
     {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}, True),
    ({"type": ["object", "null"], "properties": TAGGED[0]["properties"], "required": ["t"]},
     {"type": ["object", "null"], "properties": TAGGED[1]["properties"], "required": ["t"]}, False),
    ({"anyOf": TAGGED}, {"type": "object", "properties": {"t": {"const": "c"}}}, True),
    ({"anyOf": TAGGED}, {"type": "object", "properties": {"t": {"const": "b"}}}, False),
    ({"type": "string"}, {"type": "null"}, True),
    ({"type": "string"}, {"type": ["null", "string"]}, False),
    ({"type": "string"}, {}, False),
    ({"type": "string", "maxLength": 2}, {"type": "string", "minLength": 3}, True),
    ({"type": "string", "maxLength": 3}, {"type": "string", "minLength": 3}, False),
    ({"type": "string", "format": "date"}, {"type": "string", "format": "date-time"}, True),
    ({"type": "string", "format": "hostname"}, {"type": "string", "format": "ipv6"}, True),
    ({"type": "string", "format": "hostname"}, {"type": "string", "format": "ipv4"}, False),
    ({"type": "string", "format": "date"}, {"type": "string", "pattern": "^x"}, False),
    ({"type": "string", "format": "date"}, {"const": "unknown"}, True),
    # Valid in the format, although it would not be generated for it.
    ({"type": "string", "format": "email"}, {"const": "root@localhost"}, False),
    ({"enum": ["a", "b"]}, {"enum": ["c"]}, True),
    ({"enum": ["a", "b"]}, {"enum": ["b"]}, False),
    ({"enum": ["a", 1]}, {"type": "string"}, False),
    ({"enum": ["a", 1]}, {"type": "string", "minLength": 2}, True),
    ({"type": "string", "enum": ["a", 1]}, {"type": "integer"}, True),
    ({"const": {"t": "a"}}, TAGGED[1], True),
    ({"const": {"t": "a"}}, TAGGED[0], False),
    ({"type": "integer", "maximum": 4}, {"type": "integer", "minimum": 5}, True),
    ({"type": "integer", "maximum": 5}, {"type": "integer", "minimum": 5}, False),
    ({"type": "integer", "maximum": 4}, {"type": "number"}, False),
    ({"type": "integer"}, {"type": "number"}, False),
    ({"type": "boolean"}, {"type": "boolean"}, False),
    ({"type": "boolean"}, {"const": True}, False),
    ({"type": "array", "maxItems": 1}, {"type": "array", "minItems": 2}, True),
    ({"type": "array", "items": {"type": "string"}}, {"type": "array", "items": {"type": "null"}}, False),
    ({"type": "array", "items": {"type": "string"}, "minItems": 1},
     {"type": "array", "items": {"type": "null"}}, True),
    ({"type": "array", "minItems": 1}, {"type": "array", "items": {"type": "null"}}, False),
])
def test_one_of_branches_must_provably_exclude_each_other(left, right, excluded):
    for branches in ([left, right], [right, left], [{"oneOf": [left]}, right]):
        schema = json.dumps({"oneOf": branches})
        if excluded:
            _rust.validate_json_schema(schema)
        else:
            with pytest.raises(ValueError, match="could both match"):
                _rust.validate_json_schema(schema)
    _rust.validate_json_schema(json.dumps({"anyOf": [left, right]}))


@pytest.mark.parametrize("left,right,same", [
    ("1", "1.0", True), ("1", "10e-1", True), ("100", "1E+2", True), ("0", "-0.0e5", True), ("0.5", "5e-1", True),
    ("1", "-1", False), ("1", "10", False), ("1.5", "15", False), ("12", "102", False), ("0.1", "0.10000000000000000001", False),
    ("1e99999999999999999999", "0", False), ("[1,{\"a\":2}]", "[1.0,{\"a\":2e0}]", True), ("[1]", "[1,1]", False),
    ('{"a":1}', '{"b":1}', False), ('"1"', "1", False), ("true", "1", False),
])
def test_one_of_compares_numbers_by_value(left, right, same):
    schema = '{"oneOf":[{"const":%s},{"const":%s}]}' % (left, right)
    if same:
        with pytest.raises(ValueError, match="could both match"):
            _rust.validate_json_schema(schema)
    else:
        _rust.validate_json_schema(schema)
    if same:
        _rust.validate_json_output('{"const":%s}' % left, right)
    else:
        with pytest.raises(ValueError, match="does not satisfy"):
            _rust.validate_json_output('{"const":%s}' % left, right)


def test_discriminator_requires_its_property_in_every_branch():
    optional = [{**branch, "required": []} for branch in CLOSED]
    schema = {"oneOf": optional, "discriminator": {"propertyName": "kind", "mapping": {"cat": "#/$defs/Cat"}}}
    assert accepts(schema, '{"kind":"dog"}', 1)
    assert not accepts(schema, '{"name":"x"}', 1)
    assert not accepts(schema, "{}", 1)
    nested = {"oneOf": [schema, {"type": "object", "properties": {"kind": {"const": "cow"}}}],
              "discriminator": {"propertyName": "kind"}}
    assert accepts(nested, '{"kind":"cow"}', 1)
    assert accepts(nested, '{"kind":"cat"}', 1)
    assert not accepts(nested, "{}", 1)
    plain = {**nested, "oneOf": [{"anyOf": optional}, nested["oneOf"][1]]}
    assert accepts(plain, '{"kind":"cat"}', 1)
    assert not accepts(plain, "{}", 1)
    with pytest.raises(ValueError, match="must be an object that declares the discriminator 'size'"):
        _rust.validate_json_schema(json.dumps({"oneOf": optional, "discriminator": {"propertyName": "size"}}))
    # A definition keeps its own rules where no discriminator applies.
    shared = {"type": "object", "properties": {
        "plain": {"$ref": "#/$defs/Cat"},
        "tagged": {"anyOf": [{"$ref": "#/$defs/Cat"}], "discriminator": {"propertyName": "kind"}}},
        "$defs": {"Cat": optional[0]}}
    assert accepts(shared, '{"plain":{}}', 1)
    assert not accepts(shared, '{"tagged":{}}', 1)


def test_branches_followed_at_once_are_limited():
    def tagged(count):
        return [{"type": "object", "properties": {"n": {"type": "string"}, "k": {"const": index}}}
                for index in range(count)]

    assert accepts({"anyOf": tagged(64)}, '{"n":"x","k":63}', 1)
    half = {"type": "object", "properties": {"x": {"anyOf": tagged(32)}}}
    _rust.validate_json_schema(json.dumps({"anyOf": [half, half]}))
    for schema in ({"anyOf": tagged(65)}, {"type": "array", "items": {"anyOf": tagged(65)}},
                   {"anyOf": [half, half, {"type": "object"}]},
                   {"anyOf": [{"type": "array", "items": half}, {"type": "array", "items": {"anyOf": tagged(33)}}]}):
        with pytest.raises(ValueError, match="more than 64 anyOf branches can start the same way"):
            _rust.validate_json_schema(json.dumps(schema))
    # Fixed values are parsed as one branch, and other kinds never overlap.
    _rust.validate_json_schema(json.dumps({"anyOf": [{"const": index} for index in range(2000)]}))
    _rust.validate_json_schema(json.dumps({"anyOf": [*tagged(64), {"type": "string"}, {"type": "null"}]}))
    # Nor do unions that follow one another add up.
    _rust.validate_json_schema(json.dumps({"type": "object", "properties": {
        f"p{index}": {"anyOf": tagged(40)} for index in range(4)}}))
    with pytest.raises(ValueError, match="more than 1000 branches"):
        _rust.validate_json_schema(json.dumps({"oneOf": [{"const": index} for index in range(1001)]}))


@pytest.mark.parametrize("chunk_size", [None, 1])
def test_readings_that_become_equal_are_followed_as_one(chunk_size):
    # Every item fits both branches. Followed apart, they would double at each one.
    item = {"anyOf": [{"type": "array", "items": {"type": "integer"}},
                      {"type": "array", "items": {"type": "string"}}]}
    assert accepts({"type": "array", "items": item}, "[" + ",".join(["[]"] * 40) + "]", chunk_size)
    assert accepts({"type": "array", "items": {"anyOf": [{"const": 1}, {"type": "integer"}]}},
                   "[" + ",".join(["1"] * 40) + "]", chunk_size)


def test_proving_exclusion_stays_quick_for_deep_schemas():
    schema = {"type": "null"}
    for _ in range(40):
        schema = {"type": "object", "properties": {"x": schema, "y": {"type": "null"}}, "required": ["x", "y"]}
    with pytest.raises(ValueError, match="could both match"):
        _rust.validate_json_schema(json.dumps({"oneOf": [schema, schema]}))


def test_references_that_expand_without_bound_are_rejected():
    doubling = {f"d{index}": {"type": "object", "properties": {
        side: {"$ref": f"#/$defs/d{index + 1}"} for side in ("l", "r")}} for index in range(40)}
    doubling["d40"] = {"type": "null"}
    chain = {f"d{index}": {"type": "array", "items": {"$ref": f"#/$defs/d{index + 1}"}}
             for index in range(2000)}
    chain["d2000"] = {"type": "null"}
    values = {"e": {"enum": list(range(1000))}}
    wide = {"type": "object", "properties": {f"p{i}": {"$ref": "#/$defs/e"} for i in range(20)}}
    for schema, message in (
        ({"$ref": "#/$defs/d0", "$defs": doubling}, "too many schemas"),
        ({"$ref": "#/$defs/d0", "$defs": chain}, "nested too deeply"),
        ({**wide, "$defs": values}, "too many schemas"),
    ):
        with pytest.raises(ValueError, match=message):
            _rust.validate_json_schema(json.dumps(schema))
    # The limit counts only what references expand to.
    _rust.validate_json_schema(json.dumps({"type": "object", "properties": {
        f"p{index}": {"type": "integer"} for index in range(12_000)}}))


def test_deepest_accepted_reference_chain_can_be_generated():
    # Every link is two levels: the reference and the array it names.
    links = 62
    definitions = {f"d{index}": {"type": "array", "items": {"$ref": f"#/$defs/d{index + 1}"}}
                   for index in range(links)}
    definitions[f"d{links}"] = {"const": 1}
    schema = {"$ref": "#/$defs/d0", "$defs": definitions}
    assert accepts(schema, "[" * links + "1" + "]" * links, 1)
    definitions[f"d{links}"] = {"type": "array", "items": {"type": "array", "items": {"type": "null"}}}
    with pytest.raises(ValueError, match="nested too deeply"):
        _rust.validate_json_schema(json.dumps(schema))


def test_errors_name_the_place_that_uses_a_reference():
    schema = {"type": "object", "properties": {"age": {"$ref": "#/$defs/Age"}},
              "$defs": {"Age": {"type": "integer", "multipleOf": 2}}}
    with pytest.raises(ValueError, match=r"\$\.properties\[\"age\"\]: unsupported keyword 'multipleOf'"):
        _rust.validate_json_schema(json.dumps(schema))
    with pytest.raises(ValueError, match=r"\$\.items: oneOf branches 0 and 2 could both match"):
        _rust.validate_json_schema(
            '{"type":"array","items":{"oneOf":[{"type":"object"},{"type":"null"},{"type":"object"}]}}')
    with pytest.raises(ValueError, match="recursive"):
        _rust.validate_json_schema(
            '{"$ref":"#/$defs/A","$defs":{"A":{"type":"array","items":{"$ref":"#/$defs/A"}}}}')


def test_generated_candidate_corpus_agrees_with_independent_validator():
    rng = random.Random(71)
    schemas = [
        {"type": "string", "minLength": 1, "maxLength": 3},
        {"type": "string", "pattern": "^[A-Zé🚀]+$", "maxLength": 3},
        {
            "type": "array",
            "items": {"type": "string", "maxLength": 2},
            "minItems": 1,
            "maxItems": 2,
        },
        {
            "type": "object",
            "properties": {"value": {"type": ["string", "null"], "maxLength": 2}},
            "required": ["value"],
        },
    ]
    accepted_count = 0
    for _ in range(100):
        text = "".join(rng.choices('ABé🚀\n\\"', k=rng.randrange(5)))
        for schema, value in zip(
            schemas, [text, text, [text] * rng.randrange(4), {"value": rng.choice([text, None])}]
        ):
            document = json.dumps(value, ensure_ascii=rng.choice([True, False]))
            if accepts(schema, document, 1):
                Draft202012Validator(schema).validate(value)
                accepted_count += 1
    assert accepted_count > 50


def test_whitespace_can_share_the_token_that_completes_a_document():
    assert accepts({"type": "string"}, '"ok" \n')


@pytest.mark.parametrize("document", ["9007199254740992.1", "1e-1000", "100e-3"])
def test_integer_validation_does_not_round_fractions(document):
    with pytest.raises(ValueError, match="does not satisfy"):
        _rust.validate_json_output('{"type":"integer"}', document)


@pytest.mark.parametrize(
    "document", ["1.0", "100e-2", "1.20e1", "0e-1000", "999999999999999999999999"]
)
def test_integer_validation_uses_exact_decimal_value(document):
    _rust.validate_json_output('{"type":"integer"}', document)
    assert Decimal(document) == Decimal(document).to_integral_value()


def test_enum_and_compaction_preserve_numeric_precision():
    schema = '{"enum":[0.10000000000000000001]}'
    with pytest.raises(ValueError, match="does not satisfy"):
        _rust.validate_json_output(schema, "0.1")
    output = _rust.validate_json_output(schema, " 0.10000000000000000001 ")
    assert output == "0.10000000000000000001"


def test_invalid_schema_is_rejected_without_prefilling_models():
    from onyx_cuda.generation import generate_tokens
    from onyx_cuda.speculative import generate_speculative
    from onyx_cuda.vocabulary import TokenByteVocabulary

    options = dict(
        prompt_token_ids=[0],
        max_tokens=1,
        eos_token_ids=[],
        token_byte_vocabulary=TokenByteVocabulary([b"0"], 0, 0),
        json_schema='{"type":"integer","multipleOf":2}',
    )
    with pytest.raises(ValueError, match="unsupported keyword 'multipleOf'"):
        generate_tokens(object(), **options)
    with pytest.raises(ValueError, match="unsupported keyword 'multipleOf'"):
        generate_speculative(object(), object(), gamma=1, **options)
