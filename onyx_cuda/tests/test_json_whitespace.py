"""JSON output cannot stall on whitespace, which JSON itself allows without limit between tokens."""

import json
import re
from types import SimpleNamespace

import pytest
import torch
from jsonschema import Draft202012Validator

import onyx_cuda.generation as generation
from onyx_cuda import _rust
from onyx_cuda.vocabulary import TokenByteVocabulary

# "Invent a person." with this schema once gave nothing but whitespace until max_tokens.
PERSON = {
    "type": "object",
    "properties": {"name": {"type": "string", "maxLength": 20}, "age": {"type": "integer", "minimum": 1, "maximum": 99}},
    "required": ["name", "age"],
}
LINE = {
    "type": "object",
    "properties": {"sku": {"type": "string", "maxLength": 3}, "gift": {"type": ["boolean", "null"]},
                   "sizes": {"type": "array", "items": {"enum": [1, 12]}, "minItems": 1, "maxItems": 2}},
    "required": ["sku", "sizes"],
}
ORDER = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {"anyOf": [LINE, {"type": "null"}]}, "minItems": 2, "maxItems": 3},
                   "paid": {"type": "boolean"}},
    "required": ["lines", "paid"],
}
DOCUMENTS = [
    (PERSON, {"name": "Ada  Lovelace", "age": 36}),
    (ORDER, {"lines": [{"sku": "a b", "sizes": [1, 12], "gift": None}, None, {"sizes": [12], "sku": ""}], "paid": True}),
]
JSON_TOKEN = r'"(?:[^"\\]|\\.)*"|[\w.+-]+|[^\s\w"]'


def gaps(document):
    """For each JSON token: where it starts, how deeply it is nested, and the whitespace before it."""
    depth, end, found = 0, 0, []
    for match in re.finditer(JSON_TOKEN, document):
        found.append((match.start(), depth, match.start() - end))
        depth += (match.group() in "{[") - (match.group() in "}]")
        end = match.end()
    return found


def accepts(schema, document, size):
    """Whether generation allows this document in tokens of at most `size` bytes."""
    raw = document.encode()
    pieces = [raw[start : start + size] for start in range(0, len(raw), size)]
    vocabulary = list(dict.fromkeys(pieces))
    constraint = _rust.GrammarConstraint(vocabulary)
    constraint.compile_json_schema(json.dumps(schema))
    state = constraint.init_state()
    for token in map(vocabulary.index, pieces):
        if token not in constraint.get_valid_token_ids(state):
            return False
        state = constraint.advance_state(state, token)
    return constraint.is_match_state(state)


@pytest.mark.parametrize("sampling", [{}, {"temperature": 0.7, "top_p": 0.8, "seed": 3}, {"temperature": 1.0, "seed": 4}])
@pytest.mark.parametrize("schema", [PERSON, ORDER])
def test_a_model_that_prefers_whitespace_still_finishes(schema, sampling, monkeypatch):
    # Like real vocabularies, this one has long whitespace tokens and ones that also hold other text.
    whitespace = [b" " * 128, b"\n" * 16, b" " * 7, b"\r\n\r\n", b"\n  ", b"  ", b"\t", b" ", b"\n"]
    mixed = [b'  "', b": ", b",\n", b"}\n", b"[\n   "]
    tokens = [b"", *whitespace, *mixed, *(bytes([byte]) for byte in range(0x21, 0x7f))]
    scores = torch.tensor([[0.0 if token in whitespace else -50.0 for token in tokens]])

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
    # It filled every gap, from the first on: a line break and four columns for each level.
    assert all(length == 2 + 4 * depth for _, depth, length in gaps(document)), document


@pytest.mark.parametrize("line_break", ["\n", "\r\n"])
@pytest.mark.parametrize("indent", [None, 0, 2, 3, 4, "\t"])
def test_pretty_printed_json_is_accepted_at_any_depth(indent, line_break):
    for schema, value in DOCUMENTS:
        for _ in range(5):
            document = json.dumps(value, indent=indent).replace("\n", line_break)
            for size in (1, 3, len(document)):
                assert accepts(schema, document, size), document
            schema = {"type": "object", "properties": {"in": {"type": "array", "items": schema}, "n": {"type": "null"}}}
            value = {"in": [value], "n": None}


@pytest.mark.parametrize("schema,value", DOCUMENTS)
def test_every_gap_is_limited_only_during_generation(schema, value):
    document = json.dumps(value, separators=(",", ":"))
    for start, depth, _ in gaps(document):
        limit = 2 + 4 * depth
        for length in (limit, limit + 1, 300):
            spread = document[:start] + (" \n\t\r" * length)[:length] + document[start:]
            for size in (1, 2, len(spread)):
                assert accepts(schema, spread, size) is (length <= limit), spread
            # The check of finished output, which anything may have written, takes any JSON.
            assert json.loads(_rust.validate_json_output(json.dumps(schema), spread)) == value
