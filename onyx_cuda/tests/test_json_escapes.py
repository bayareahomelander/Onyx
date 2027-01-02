"""JSON output writes plain characters as they are, although JSON also allows each as a \\u escape."""

import json
import re
from types import SimpleNamespace

import pytest
import torch
from jsonschema import Draft202012Validator

import onyx_cuda.generation as generation
from onyx_cuda import _rust
from onyx_cuda.vocabulary import TokenByteVocabulary

PLAIN = [chr(code) for code in range(0x20, 0x7f) if chr(code) not in '"\\']
# "Write an order for three office supplies." with this schema once gave the key "line\u0073".
ORDER = {
    "type": "object",
    "properties": {
        "lines": {"type": "array", "minItems": 3, "maxItems": 3, "items": {
            "type": "object",
            "properties": {"sku": {"type": "string", "maxLength": 10},
                           "quantity": {"type": "integer", "minimum": 1, "maximum": 50}},
            "required": ["sku", "quantity"]}},
        "paid": {"type": "boolean"}},
    "required": ["lines", "paid"],
}
# Forced letters in strings as well as keys, and keys and strings that can hold characters JSON escapes.
NOTE = {
    "type": "object",
    "properties": {
        "code": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{2}$"},
        "greeting": {"type": "string", "pattern": "^Dear .+, hello", "minLength": 18, "maxLength": 30},
        "kind": {"enum": ["by \"tram\"", "on foot"]},
        "café": {"anyOf": [{"type": "string", "minLength": 2, "maxLength": 8}, {"const": "closed"}]},
        'in "mm"': {"type": "integer", "minimum": 1, "maximum": 9}},
    "required": ["code", "greeting", "kind", "café", 'in "mm"'],
}


def first_refused(schema, document):
    """Where generation refuses this document, one byte at a time; None if it allows all of it."""
    constraint = _rust.GrammarConstraint([bytes([byte]) for byte in range(256)])
    constraint.compile_json_schema(json.dumps(schema))
    state = constraint.init_state()
    for offset, byte in enumerate(document.encode()):
        if byte not in constraint.get_valid_token_ids(state):
            return offset
        state = constraint.advance_state(state, byte)
    assert constraint.is_match_state(state)
    return None


@pytest.mark.parametrize("sampling", [{}, {"temperature": 0.7, "top_p": 0.8, "seed": 3}, {"temperature": 1.0, "seed": 4}])
@pytest.mark.parametrize("schema", [ORDER, NOTE])
def test_a_model_that_prefers_escapes_writes_plain_characters_directly(schema, sampling, monkeypatch):
    # It escapes whatever it can, mostly characters up to U+00FF, as models do.
    digits = [b"%x" % digit for digit in range(16)]
    liked = {b"\\u": 9.0, b"\\u00": 12.0, b"\\": 6.0, **dict.fromkeys(digits, 3.0), b"0": 3.5, b"6": 4.0}
    tokens = [b"", b"\\u", b"\\u00", *(bytes([byte]) for byte in range(0x20, 0x7f)), b"\xc3", b"\xa9", b'":', b'",']
    scores = torch.tensor([[liked.get(token, 0.0) for token in tokens]])

    def masked(logits, valid):
        result = torch.full_like(logits, -torch.inf)
        result[..., valid] = logits[..., valid]
        return result

    cache = SimpleNamespace(past_key_values=None, extend=lambda model, token_ids: scores[:, None])
    monkeypatch.setattr(generation, "CacheState", SimpleNamespace(from_prefill=lambda *_: cache))
    monkeypatch.setattr(generation, "prefill", lambda *_: SimpleNamespace(logits=scores, past_key_values=None))
    monkeypatch.setattr(generation, "apply_grammar_mask", masked)
    monkeypatch.setattr(generation, "grammar_argmax", lambda *args: masked(*args).argmax(-1))

    result = generation.generate_tokens(
        object(), [1], 1000, 0, json_schema=json.dumps(schema),
        token_byte_vocabulary=TokenByteVocabulary(tokens, 1, 1), **sampling)
    document = b"".join(tokens[token] for token in result.token_ids).decode()
    assert result.finish_reason == "stop", document
    Draft202012Validator(schema).validate(json.loads(document))
    # Strings that are free to hold other characters do hold escapes, but of no plain character.
    escapes = {chr(int(digits, 16)) for digits in re.findall(r"\\(?:u(.{4})|.)", document) if digits}
    assert escapes and not escapes & set(PLAIN), document


@pytest.mark.parametrize("character", PLAIN)
def test_plain_characters_are_refused_as_escapes_only_during_generation(character):
    word, escape = f"a{character}b", f"a\\u{ord(character):04x}b"
    strings = [{"type": "string"}, {"type": "string", "minLength": 3, "maxLength": 3},
               {"type": "string", "pattern": "^a[ -~]b$"}, {"const": word}, {"enum": ["a", word]}]
    cases = [(schema, word, f'"{escape}"') for schema in strings]
    cases.append(({"type": "object", "properties": {word: {"type": "null"}}, "required": [word]},
                  {word: None}, f'{{"{escape}":null}}'))
    for schema, value, document in cases:
        assert json.loads(document) == value
        assert first_refused(schema, json.dumps(value, separators=(",", ":"))) is None
        # Refused at the latest by the digit that leaves no other character.
        assert document.index("\\") <= first_refused(schema, document) < document.rindex("b"), document
        # The check of finished output, which anything may have written, takes any JSON.
        assert json.loads(_rust.validate_json_output(json.dumps(schema), document)) == value


@pytest.mark.parametrize("name,text", [
    ("time", "08:00:00Z"), ("date", "2027-01-01"), ("date-time", "2027-01-01T08:00:00.5+01:00"),
    ("duration", "P1DT2H"), ("email", "a.b+c/d@example.org"), ("hostname", "db-1.example.org"),
    ("ipv4", "10.0.0.1"), ("ipv6", "fe80::10.0.0.1"), ("uuid", "2eb8aa08-aa98-11ea-b4aa-73b441d16380"),
])
def test_formats_are_written_without_escapes(name, text):
    # A small model once wrote a time as "08:00\u003a00Z".
    schema = {"type": "string", "format": name}
    assert first_refused(schema, json.dumps(text)) is None
    for position, character in enumerate(text, 1):
        document = f'"{text[:position - 1]}\\u{ord(character):04x}{text[position:]}"'
        assert json.loads(document) == text
        # The backslash is refused, or the "u" in the name of an email, which can hold "\/".
        assert first_refused(schema, document) in (position, position + (name == "email")), document
        assert json.loads(_rust.validate_json_output(json.dumps(schema), document)) == text


@pytest.mark.parametrize("text,document", [
    ('"\\/\b\f\n\r\t', r'"\"\\\/\b\f\n\r\t"'),
    ('"\\\n', r'"\u0022\u005C\u000a"'),
    ("\0\x1f\x7f\x80", r'"\u0000\u001F\u007f\u0080"'),
    ("é中\ue000\uffff", r'"\u00e9\u4E2D\ue000\uFFFF"'),
    ("🚀\U0010ffff", r'"\ud83d\uDE80\udbff\udfff"'),
])
def test_escapes_that_are_needed_or_common_are_kept(text, document):
    # The pattern names every character, so none of them passes as another.
    for schema in ({"type": "string"}, {"type": "string", "minLength": len(text), "maxLength": len(text)},
                   {"type": "string", "pattern": "^" + re.sub(r"([\\/])", r"\\\1", text) + "$"}):
        assert json.loads(document) == text
        assert first_refused(schema, document) is None
    schema = {"type": "object", "properties": {text: {"type": "null"}}, "required": [text]}
    assert first_refused(schema, f"{{{document}:null}}") is None
