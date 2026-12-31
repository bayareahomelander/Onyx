import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import onyx_cuda.server as server
from onyx_cuda import _rust
from onyx_cuda.server import (
    MODEL_ID,
    ChatCompletionRequest,
    create_app,
    prepare_generation,
)


class FakeTokenizer:
    eos_token_id = 99

    def __init__(self, decoded):
        self.decoded = decoded

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert add_generation_prompt is True
        return [1, 2, 3] if tokenize else "prompt"

    def encode(self, text, add_special_tokens=False):
        return {"STOP": [40]}.get(text, [41])

    def decode(self, token_ids, skip_special_tokens=False):
        assert skip_special_tokens is True
        return self.decoded[tuple(token_ids)]


def _engine(tokenizer):
    draft = SimpleNamespace(model=object(), tokenizer=tokenizer)
    target = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(vocab_size=100)),
        tokenizer=tokenizer,
    )
    return SimpleNamespace(draft=draft, target=target)


def _result(token_ids, finish_reason, timings=None):
    return SimpleNamespace(
        token_ids=token_ids,
        finish_reason=finish_reason,
        timings=timings,
    )


def _timings(*, speed, acceptance, ttft, iterations, total=0.5):
    return SimpleNamespace(
        decode_tokens_per_second=speed,
        acceptance_rate=acceptance,
        time_to_first_token_seconds=ttft,
        speculative_iteration_count=iterations,
        total_seconds=total,
    )


def _fake_generation(monkeypatch, results):
    calls = []

    def generate(arguments):
        calls.append(arguments.copy())
        result = results[len(calls) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(server, "_generate", generate)
    # Without stop strings, collection must not pay for per-token decoding.
    monkeypatch.setattr(
        server, "_completion_event_iter",
        lambda *_: pytest.fail("non-streaming requests without stop must not decode events"),
    )
    return calls


def test_non_streaming_chat_completion_returns_usage_reason_and_metrics(monkeypatch):
    tokenizer = FakeTokenizer({(10, 99): "Hello"})
    engine = _engine(tokenizer)
    calls = _fake_generation(
        monkeypatch,
        [
            _result(
                [10, 99],
                "eos",
                _timings(speed=12.5, acceptance=0.5, ttft=0.01, iterations=3),
            )
        ],
    )

    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["id"].startswith("chatcmpl-")
    assert isinstance(body["created"], int)
    assert body["model"] == "onyx-speculative"
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }
    ]
    assert body["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }
    assert body["onyx_metrics"] == {
        "tokens_per_second": 12.5,
        "acceptance_rate": 0.5,
        "ttft_ms": 10.0,
        "grammar_constrained": False,
        "speculative_iterations": 3,
        "speculative": True,
        "total_ms": 500.0,
    }
    assert len(calls) == 1
    assert "measure" not in calls[0]  # The API runs without stage synchronization.
    assert calls[0]["draft_model"] is engine.draft.model
    assert calls[0]["target_model"] is engine.target.model


def test_stop_length_and_multiple_choices_use_final_choice_metrics(monkeypatch):
    tokenizer = FakeTokenizer(
        {
            (20, 21): "first STOP ignored",
            (22,): "second",
        }
    )
    results = [
        _result(
            [20, 21],
            "stop",
            _timings(speed=5.0, acceptance=1.0, ttft=0.01, iterations=2),
        ),
        _result(
            [22],
            "length",
            _timings(speed=7.0, acceptance=0.25, ttft=0.02, iterations=4),
        ),
    ]
    calls = []

    def fake_iter(arguments, _tokenizer, stop):
        # Text stops end non-streaming generation through the decoded event stream.
        calls.append(arguments.copy())
        assert stop == ["STOP"]
        return iter([SimpleNamespace(result=results[len(calls) - 1])])

    monkeypatch.setattr(server, "_completion_event_iter", fake_iter)
    monkeypatch.setattr(server, "_generate", lambda _arguments: pytest.fail("stop requests use text stops"))

    with TestClient(create_app(engine=_engine(tokenizer))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "n": 2,
                "temperature": 0.5,
                "stop": ["STOP"],
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "first "},
            "finish_reason": "stop",
        },
        {
            "index": 1,
            "message": {"role": "assistant", "content": "second"},
            "finish_reason": "length",
        },
    ]
    assert body["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 3,
        "total_tokens": 6,
    }
    assert body["onyx_metrics"] == {
        "tokens_per_second": 7.0,
        "acceptance_rate": 0.25,
        "ttft_ms": 20.0,
        "grammar_constrained": False,
        "speculative_iterations": 4,
        "speculative": True,
        "total_ms": 500.0,
    }
    assert len(calls) == 2
    assert all(call["stop_sequences"] == [[40]] for call in calls)


def test_greedy_choices_are_generated_once_and_repeated(monkeypatch):
    tokenizer = FakeTokenizer({(20, 21): "same"})
    calls = _fake_generation(monkeypatch, [_result([20, 21], "length")])
    with TestClient(create_app(engine=_engine(tokenizer))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "n": 3, "seed": 7},
        )

    assert response.status_code == 200
    body = response.json()
    assert len(calls) == 1
    assert [choice["index"] for choice in body["choices"]] == [0, 1, 2]
    assert {choice["message"]["content"] for choice in body["choices"]} == {"same"}
    assert {choice["finish_reason"] for choice in body["choices"]} == {"length"}
    # Usage still counts each returned choice.
    assert body["usage"]["completion_tokens"] == 6


def test_greedy_json_choices_are_decoded_and_validated_once(monkeypatch):
    decoded = []

    class CountingTokenizer(FakeTokenizer):
        def decode(self, token_ids, skip_special_tokens=False):
            decoded.append(list(token_ids))
            return super().decode(token_ids, skip_special_tokens)

    text = ' { "content": "Ready" } '
    calls = _fake_generation(monkeypatch, [_result([31, 32], "stop")])
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: object())
    validated = []
    validate_json_response = server._validate_json_response

    def counting_validate(schema, output):
        validated.append(output)
        return validate_json_response(schema, output)

    monkeypatch.setattr(server, "_validate_json_response", counting_validate)
    schema = {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}
    with TestClient(create_app(engine=_engine(CountingTokenizer({(31, 32): text})))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "json_schema": schema,
                  "compact_json": True, "n": 3},
        )

    assert response.status_code == 200
    body = response.json()
    assert len(calls) == 1
    assert decoded == [[31, 32]]
    assert validated == [text]
    assert [choice["index"] for choice in body["choices"]] == [0, 1, 2]
    assert {(choice["message"]["content"], choice["finish_reason"]) for choice in body["choices"]} == {
        ('{"content":"Ready"}', "stop")
    }
    assert body["usage"]["completion_tokens"] == 6


@pytest.mark.parametrize("stream", [False, True])
def test_speculative_false_runs_the_target_alone_on_a_speculative_server(monkeypatch, stream):
    timings = _timings(speed=30.0, acceptance=None, ttft=0.04, iterations=None, total=1.5)
    calls = _fake_generation(monkeypatch, [_result([10, 99], "eos", timings)] * 3)
    stream_calls = _fake_stream(
        monkeypatch, [SimpleNamespace(text="Hello"), SimpleNamespace(result=_result([10, 99], "eos", timings))]
    )

    def metrics(response):
        if not stream:
            return response.json()["onyx_metrics"]
        return json.loads(_parse_sse(response.text)[-2])["onyx_metrics"]

    with TestClient(create_app(engine=_engine(FakeTokenizer({(10, 99): "Hello"})))) as client:
        server_gamma = client.app.state.speculative_gamma
        responses = [
            client.post("/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "Hi"}], "stream": stream, **extra})
            for extra in ({}, {"speculative": False}, {"temperature": 0.7})
        ]

    assert server_gamma > 0
    assert [response.status_code for response in responses] == [200, 200, 200]
    gammas = ([call["arguments"]["gamma"] for call in stream_calls] if stream
              else [call["gamma"] for call in calls])
    assert gammas == [server_gamma, 0, server_gamma]
    assert [metrics(response)["speculative"] for response in responses] == [True, False, True]
    assert metrics(responses[1])["total_ms"] == 1500.0


@pytest.mark.parametrize("temperature", [0, 0.7])
def test_speculative_true_needs_server_speculation(monkeypatch, temperature):
    calls = _fake_generation(monkeypatch, [_result([20], "length")])
    body = {"messages": [{"role": "user", "content": "Hi"}], "speculative": True, "temperature": temperature}
    with TestClient(create_app(engine=_engine(FakeTokenizer({(20,): "a"})), gamma=0)) as client:
        disabled = client.post("/v1/chat/completions", json=body)
    assert disabled.status_code == 422
    assert "runs the target alone" in disabled.text
    assert calls == []
    with TestClient(create_app(engine=_engine(FakeTokenizer({(20,): "a"})))) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
        assert [call["gamma"] for call in calls] == [client.app.state.speculative_gamma]


@pytest.mark.parametrize("seed", [42, -(2**63), 2**64 - 1, None])
def test_sampled_choices_get_distinct_reproducible_seeds(monkeypatch, seed):
    tokenizer = FakeTokenizer({(20,): "a", (21,): "b", (22,): "c"})
    calls = _fake_generation(
        monkeypatch, [_result([token], "length") for token in (20, 21, 22) * 2]
    )
    body = {"messages": [{"role": "user", "content": "Hi"}], "n": 3, "temperature": 0.8,
            "seed": seed}
    with TestClient(create_app(engine=_engine(tokenizer))) as client:
        for _ in range(2):
            assert client.post("/v1/chat/completions", json=body).status_code == 200

    seeds = [call["seed"] for call in calls]
    # A repeated request reproduces every choice.
    assert seeds[:3] == seeds[3:]
    if seed is None:
        assert seeds == [None] * 6
        return
    # Choice 0 matches n=1; the same seed for every choice would repeat one sample.
    assert seeds[0] == seed
    assert len(set(seeds[:3])) == 3
    assert all(-(2**63) <= value <= 2**64 - 1 for value in seeds)


def test_regex_response_is_grammar_constrained(monkeypatch):
    tokenizer = FakeTokenizer({(30,): "CUDA Ready"})
    engine = _engine(tokenizer)
    calls = _fake_generation(monkeypatch, [_result([30], "stop")])
    vocabulary = object()
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: vocabulary)

    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "regex": "CUDA Ready",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "CUDA Ready"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["onyx_metrics"]["grammar_constrained"] is True
    assert body["onyx_metrics"]["tokens_per_second"] is None
    assert calls[0]["regex"] == "CUDA Ready"
    assert calls[0]["token_byte_vocabulary"] is vocabulary


@pytest.mark.parametrize(
    ("text", "compact_json", "expected"),
    [
        (' { "content": "Ready" } ', True, '{"content":"Ready"}'),
        (' { "content": "Ready" } ', False, ' { "content": "Ready" } '),
    ],
)
def test_json_response_compacts_only_when_requested(monkeypatch, text, compact_json, expected):
    tokenizer = FakeTokenizer({(31,): text})
    engine = _engine(tokenizer)
    calls = _fake_generation(monkeypatch, [_result([31], "stop")])
    vocabulary = object()
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: vocabulary)
    schema = {
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "required": ["content"],
    }

    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "json_schema": schema,
                "compact_json": compact_json,
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == expected
    assert body["onyx_metrics"]["grammar_constrained"] is True
    assert json.loads(calls[0]["json_schema"]) == schema
    assert calls[0]["token_byte_vocabulary"] is vocabulary


def test_json_compaction_preserves_numeric_precision(monkeypatch):
    text = ' { "value": 0.10000000000000000001 } '
    engine = _engine(FakeTokenizer({(31,): text}))
    _fake_generation(monkeypatch, [_result([31], "stop")])
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: object())
    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "json_schema": {"type": "object", "properties": {"value": {"type": "number"}}},
            },
        )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == '{"value":0.10000000000000000001}'


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "finish_reason,text", [("length", ' { "answer":'), ("stop", '{"answer":"yes"}')]
)
@pytest.mark.parametrize(
    "answer",
    [
        {"answer": {"type": "string"}},
        {"answer": {"anyOf": [{"$ref": "#/$defs/Answer"}, {"type": "null"}]}},
    ],
)
def test_response_format_and_json_exhaustion_contract(
    monkeypatch, stream, finish_reason, text, answer
):
    engine = _engine(FakeTokenizer({(31,): text}))
    result = _result([31], finish_reason)
    calls = _fake_generation(monkeypatch, [result])
    stream_calls = _fake_stream(
        monkeypatch, [SimpleNamespace(text=text), SimpleNamespace(result=result)]
    )
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: object())
    schema = {
        "type": "object",
        "properties": answer,
        "required": ["answer"],
        "$defs": {"Answer": {"const": "yes", "type": "string"}},
    }
    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "max_completion_tokens": 1,
                "seed": 42,
                "temperature": 0.8,
                "stream": stream,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": schema, "strict": True},
                },
            },
        )
    assert response.status_code == 200
    if stream:
        events = _parse_sse(response.text)
        assert events[-1] == "[DONE]"
        chunks = [json.loads(event) for event in events[:-1]]
        assert not any("error" in chunk for chunk in chunks)
        assert chunks[-1]["choices"][0]["finish_reason"] == finish_reason
        assert (
            "".join(chunk["choices"][0]["delta"].get("content") or "" for chunk in chunks) == text
        )
        arguments = stream_calls[0]["arguments"]
    else:
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == finish_reason
        assert choice["message"]["content"] == text
        assert response.json()["usage"]["completion_tokens"] == 1
        arguments = calls[0]
    assert arguments["seed"] == 42
    assert arguments["max_tokens"] == 1
    assert json.loads(arguments["json_schema"]) == schema


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "options,status",
    [
        ({"tools": []}, 422),
        ({"regex": "CUDA Ready", "stop": " Ready"}, 422),
        ({"regex": "CUDA Ready", "stop": [" Ready"]}, 422),
        ({"regex": "", "stop": "END"}, 422),
        ({"regex": "["}, 400),
        ({"regex": "a$b"}, 400),
        ({"json_schema": {"type": "string", "pattern": "^[0-9]{5}$", "maxLength": 3}}, 400),
        ({"json_schema": {"oneOf": [{"type": "object"}, {"type": "object"}]}}, 400),
        ({"json_schema": {"$ref": "#/$defs/A", "$defs": {"A": {"$ref": "#/$defs/A"}}}}, 400),
        ({"json_schema": {"type": "string", "pattern": "^[0-9]{5}$", "minLength": 6}}, 400),
        ({"response_format": {"type": "json_object"}}, 422),
        (
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "age", "schema": {"type": "integer", "multipleOf": 2}},
                }
            },
            400,
        ),
    ],
)
def test_unsupported_request_fails_before_generation_or_sse(monkeypatch, stream, options, status):
    calls = _fake_generation(monkeypatch, [])
    stream_calls = _fake_stream(monkeypatch, [])
    with TestClient(create_app(engine=_engine(FakeTokenizer({})))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": stream,
                **options,
            },
        )
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert calls == stream_calls == []


@pytest.mark.parametrize(
    "options",
    [
        {"regex": "(a|b)*a(a|b){24}"},
        {"json_schema": {"type": "string", "pattern": "(a|b)*a(a|b){24}"}},
    ],
)
def test_exponential_pattern_is_rejected_instead_of_exhausting_memory(monkeypatch, options):
    # Unbounded, this DFA needs minutes and gigabytes on the event loop.
    calls = _fake_generation(monkeypatch, [])
    with TestClient(create_app(engine=_engine(FakeTokenizer({})))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], **options},
        )
    assert response.status_code == 400
    assert "size limit" in response.json()["detail"]
    assert calls == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "constraint",
    [
        {"regex": "CUDA Ready"},
        {
            "json_schema": {
                "type": "object",
                "properties": {"home": {"$ref": "#/$defs/Zip"}, "work": {"$ref": "#/$defs/Zip"}},
                "required": ["home"],
                "$defs": {"Zip": {"type": "string", "pattern": "^[0-9]{5}$"}},
            }
        },
    ],
)
def test_request_grammar_compiles_once_and_generation_receives_it(monkeypatch, stream, constraint):
    [(kind, value)] = constraint.items()
    text = "CUDA Ready" if kind == "regex" else '{"home":"12345"}'
    result = _result([31], "stop")
    calls = _fake_generation(monkeypatch, [result])
    stream_calls = _fake_stream(monkeypatch, [SimpleNamespace(text=text), SimpleNamespace(result=result)])
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: object())
    native = _rust.CompiledGrammar
    compiled = []

    class CountingGrammar:
        @staticmethod
        def regex(pattern):
            compiled.append(native.regex(pattern))
            return compiled[-1]

        @staticmethod
        def json_schema(schema):
            compiled.append(native.json_schema(schema))
            return compiled[-1]

    def validated_again(*_args, **_kwargs):
        pytest.fail("compiling the grammar already validated the request")

    monkeypatch.setattr(_rust, "CompiledGrammar", CountingGrammar)
    monkeypatch.setattr(_rust, "GrammarConstraint", validated_again)
    monkeypatch.setattr(_rust, "validate_json_schema", validated_again)
    with TestClient(create_app(engine=_engine(FakeTokenizer({(31,): text})))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "stream": stream, **constraint},
        )

    assert response.status_code == 200
    assert "error" not in response.text
    [grammar] = compiled
    assert (grammar.kind, grammar.source) == (kind, value if kind == "regex" else json.dumps(value))
    # Generation installs this grammar rather than compiling the source again.
    arguments = stream_calls[0]["arguments"] if stream else calls[0]
    assert arguments["grammar"] is grammar
    assert arguments[kind] == grammar.source


@pytest.mark.parametrize("stream", [False, True])
def test_http_schema_rejects_decimal_precision_loss(monkeypatch, stream):
    engine = _engine(FakeTokenizer({}))
    calls = _fake_generation(monkeypatch, [])
    body = (
        '{"messages":[{"role":"user","content":"Hi"}],'
        '"json_schema":{"enum":[0.10000000000000000001]},'
        '"stream":' + json.dumps(stream) + "}"
    )
    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions", content=body, headers={"Content-Type": "application/json"}
        )
    assert response.status_code == 400
    assert "loses precision" in response.text
    assert calls == []


def _parse_sse(body: str) -> list[str]:
    payloads = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        data = []
        for line in block.splitlines():
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            payloads.append("\n".join(data))
    return payloads


@pytest.mark.parametrize("text", ["not json", '{"content":1}', "{}"])
@pytest.mark.parametrize("stream", [False, True])
def test_json_response_never_reports_success_for_invalid_decoded_output(monkeypatch, text, stream):
    engine = _engine(FakeTokenizer({(31,): text}))
    _fake_generation(monkeypatch, [_result([31], "stop")])
    _fake_stream(
        monkeypatch, [SimpleNamespace(text=text), SimpleNamespace(result=_result([31], "stop"))]
    )
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: object())
    schema = {
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "required": ["content"],
    }
    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "json_schema": schema,
                "stream": stream,
            },
        )
    if not stream:
        assert response.status_code == 400
    else:
        events = _parse_sse(response.text)
        assert events[-1] == "[DONE]"
        chunks = [json.loads(event) for event in events[:-1]]
        assert any("error" in chunk for chunk in chunks)
        assert not any(
            choice["finish_reason"] is not None
            for chunk in chunks
            for choice in chunk.get("choices", [])
        )


def _fake_stream(monkeypatch, events, error=None):
    calls = []

    def fake_iter(arguments, tokenizer, stop):
        calls.append({"arguments": arguments.copy(), "stop": stop})

        def gen():
            yield from events
            if error is not None:
                raise error

        return gen()

    monkeypatch.setattr(server, "_completion_event_iter", fake_iter)
    return calls


def test_streaming_chunks_preserve_id_and_real_finish_reason(monkeypatch):
    engine = _engine(FakeTokenizer({}))
    collected = []

    def generate(_arguments):
        collected.append(1)
        raise AssertionError("streaming must not collect generate_speculative")

    monkeypatch.setattr(server, "_generate", generate)
    calls = _fake_stream(
        monkeypatch,
        [
            SimpleNamespace(text="Hel"),
            SimpleNamespace(text="lo"),
            SimpleNamespace(result=_result(
                [10, 11], "eos", _timings(speed=12.5, acceptance=0.5, ttft=0.01, iterations=3))),
        ],
    )

    with TestClient(create_app(engine=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
                "stop": ["END"],
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    payloads = _parse_sse(response.text)
    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(item) for item in payloads[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(
        chunk["choices"][0]["delta"]["content"]
        for chunk in chunks
        if chunk["choices"][0]["delta"].get("content")
    )
    assert content == "Hello"
    finished = [chunk for chunk in chunks if chunk["choices"][0]["finish_reason"] is not None]
    assert len(finished) == 1
    assert finished[0]["choices"][0]["finish_reason"] == "stop"
    # Only the finishing chunk carries usage and metrics, as non-streaming responses report them.
    assert finished[0]["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert finished[0]["onyx_metrics"] == {
        "tokens_per_second": 12.5,
        "acceptance_rate": 0.5,
        "ttft_ms": 10.0,
        "grammar_constrained": False,
        "speculative_iterations": 3,
        "speculative": True,
        "total_ms": 500.0,
    }
    assert not any("usage" in chunk or "onyx_metrics" in chunk for chunk in chunks if chunk is not finished[0])
    assert {chunk["id"] for chunk in chunks} == {chunks[0]["id"]}
    assert {chunk["created"] for chunk in chunks} == {chunks[0]["created"]}
    assert {chunk["model"] for chunk in chunks} == {MODEL_ID}
    assert collected == []
    assert "measure" not in calls[0]["arguments"]
    assert calls[0]["stop"] == ["END"]


def test_streaming_rejects_n_and_unknown_model_before_generation(monkeypatch):
    calls = _fake_stream(monkeypatch, [])

    with TestClient(create_app(engine=_engine(FakeTokenizer({})))) as client:
        many = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "stream": True, "n": 2},
        )
        missing = client.post(
            "/v1/chat/completions",
            json={
                "model": "missing",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )
        invalid = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "stream": True, "top_p": 0},
        )

    assert many.status_code == 422
    assert "stream=true supports only n=1" in many.json()["detail"][0]["msg"]
    assert missing.status_code == 400
    assert "missing" in missing.json()["detail"]
    assert invalid.status_code == 422
    assert calls == []


@pytest.mark.parametrize(
    ("error", "error_type", "message"),
    [
        (ValueError("invalid regex"), "invalid_request", "invalid regex"),
        (
            RuntimeError("CUDA is unavailable"),
            "service_unavailable",
            "Model or CUDA service unavailable",
        ),
        (LookupError("private traceback detail"), "server_error", "Internal server error"),
    ],
)
def test_streaming_mid_stream_errors_emit_event_and_done(monkeypatch, error, error_type, message):
    _fake_stream(monkeypatch, [SimpleNamespace(text="He")], error=error)
    tokenizer = FakeTokenizer({(10,): "Ready"})

    with TestClient(create_app(engine=_engine(tokenizer)), raise_server_exceptions=False) as client:
        streamed = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )
        monkeypatch.setattr(server, "_generate", lambda _arguments: _result([10], "stop"))
        valid = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

    payloads = _parse_sse(streamed.text)
    assert streamed.status_code == 200
    assert payloads[-1] == "[DONE]"
    events = [json.loads(item) for item in payloads[:-1]]
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert events[1]["choices"][0]["delta"]["content"] == "He"
    assert events[-1] == {"error": {"message": message, "type": error_type}}
    assert "traceback" not in streamed.text.lower()
    assert "private traceback detail" not in streamed.text
    assert valid.status_code == 200


def test_cancelled_stream_releases_lock_and_grammar(monkeypatch):
    tokenizer = FakeTokenizer({(10,): "Ready"})
    started = threading.Event()
    release = threading.Event()
    grammar_states = {"live"}

    def fake_iter(_arguments, _tokenizer, _stop):
        def gen():
            try:
                started.set()
                assert release.wait(timeout=5)
                yield SimpleNamespace(text="Hello")
                yield SimpleNamespace(result=_result([10], "stop"))
            finally:
                grammar_states.clear()

        return gen()

    monkeypatch.setattr(server, "_completion_event_iter", fake_iter)
    monkeypatch.setattr(server, "_generate", lambda _arguments: _result([10], "stop"))

    async def exercise():
        app = create_app(engine=_engine(tokenizer))
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                cancelled = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
                    )
                )
                assert await asyncio.to_thread(started.wait, 5)
                cancelled.cancel()
                await asyncio.sleep(0)
                waiting = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "Hi"}]},
                    )
                )
                await asyncio.sleep(0.05)
                lock = app.state.engine_locks[MODEL_ID]
                assert lock.locked()
                assert grammar_states == {"live"}
                assert not waiting.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                assert (await waiting).status_code == 200
                assert not lock.locked()
                assert grammar_states == set()

    asyncio.run(exercise())


def test_overlapping_requests_serialize_engine_and_leave_routes_responsive(monkeypatch):
    tokenizer = FakeTokenizer({(10,): "Ready"})
    started = threading.Event()
    release = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0

    def generate(_arguments):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        started.set()
        try:
            assert release.wait(timeout=5)
            return _result([10], "stop")
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(server, "_generate", generate)
    payload = {"messages": [{"role": "user", "content": "Hi"}]}

    with TestClient(create_app(engine=_engine(tokenizer))) as client:
        with ThreadPoolExecutor(max_workers=3) as executor:
            first = executor.submit(client.post, "/v1/chat/completions", json=payload)
            try:
                assert started.wait(timeout=5)
                second = executor.submit(client.post, "/v1/chat/completions", json=payload)
                root = executor.submit(client.get, "/")
                assert root.result(timeout=2).status_code == 200
                assert not second.done()
            finally:
                release.set()

            assert first.result(timeout=5).status_code == 200
            assert second.result(timeout=5).status_code == 200

    assert max_active == 1


def test_grammar_compilation_leaves_the_event_loop_responsive(monkeypatch):
    _fake_generation(monkeypatch, [_result([30], "stop")])
    monkeypatch.setattr(server, "_build_vocabulary", lambda *_args: object())
    started, release = threading.Event(), threading.Event()
    compile_threads = []
    compile_request_grammar = server._compile_request_grammar

    def slow_compile(regex, json_schema):
        # Stands in for a DFA that takes about a second to build.
        compile_threads.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=5)
        return compile_request_grammar(regex, json_schema)

    monkeypatch.setattr(server, "_compile_request_grammar", slow_compile)
    payload = {"messages": [{"role": "user", "content": "Hi"}], "regex": "CUDA Ready"}

    async def exercise():
        app = create_app(engine=_engine(FakeTokenizer({(30,): "CUDA Ready"})))
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                completion = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
                try:
                    assert await asyncio.to_thread(started.wait, 5)
                    # Compiling on the event loop would hold this until it finished.
                    root = await asyncio.wait_for(client.get("/"), 2)
                    assert root.status_code == 200
                    assert not completion.done()
                finally:
                    release.set()
                response = await completion
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == "CUDA Ready"
        return threading.get_ident()

    event_loop_thread = asyncio.run(exercise())
    assert len(compile_threads) == 1
    assert compile_threads[0] != event_loop_thread


def test_cancelled_request_holds_lock_until_generation_stops(monkeypatch):
    tokenizer = FakeTokenizer({(10,): "Ready"})
    started = threading.Event()
    release = threading.Event()

    def generate(_arguments):
        started.set()
        assert release.wait(timeout=5)
        return _result([10], "stop")

    monkeypatch.setattr(server, "_generate", generate)
    payload = {"messages": [{"role": "user", "content": "Hi"}]}

    async def exercise():
        app = create_app(engine=_engine(tokenizer))
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                cancelled = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
                assert await asyncio.to_thread(started.wait, 5)
                cancelled.cancel()
                await asyncio.sleep(0)
                waiting = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
                await asyncio.sleep(0.05)
                lock = app.state.engine_locks[MODEL_ID]
                assert lock.locked()
                assert not waiting.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                assert (await waiting).status_code == 200
                assert not lock.locked()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "invalid_field",
    [
        {"top_p": 0},
        {"json_schema": "not an object"},
    ],
)
def test_request_validation_stays_422_and_does_not_generate(monkeypatch, invalid_field):
    tokenizer = FakeTokenizer({(10,): "Ready"})
    calls = _fake_generation(monkeypatch, [_result([10], "stop")])

    with TestClient(create_app(engine=_engine(tokenizer))) as client:
        invalid = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                **invalid_field,
            },
        )
        valid = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

    assert invalid.status_code == 422
    assert valid.status_code == 200
    assert len(calls) == 1


def test_unknown_model_stays_400_and_next_request_succeeds(monkeypatch):
    tokenizer = FakeTokenizer({(10,): "Ready"})
    calls = _fake_generation(monkeypatch, [_result([10], "stop")])

    with TestClient(create_app(engine=_engine(tokenizer))) as client:
        invalid = client.post(
            "/v1/chat/completions",
            json={
                "model": "missing",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        valid = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

    assert invalid.status_code == 400
    assert "missing" in invalid.json()["detail"]
    assert valid.status_code == 200
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (ValueError("invalid regex"), 400, "invalid regex"),
        (
            RuntimeError("CUDA is unavailable"),
            503,
            "Model or CUDA service unavailable",
        ),
        (
            OSError("model is unavailable"),
            503,
            "Model or CUDA service unavailable",
        ),
        (LookupError("private traceback detail"), 500, "Internal server error"),
    ],
)
def test_generation_errors_are_mapped_and_next_request_succeeds(
    monkeypatch, error, status_code, detail
):
    tokenizer = FakeTokenizer({(10,): "Ready"})
    calls = _fake_generation(
        monkeypatch,
        [error, _result([10], "stop")],
    )

    with TestClient(create_app(engine=_engine(tokenizer)), raise_server_exceptions=False) as client:
        failed = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )
        valid = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

    assert failed.status_code == status_code
    assert failed.json() == {"detail": detail}
    assert "traceback" not in failed.text.lower()
    assert valid.status_code == 200
    assert len(calls) == 2


@pytest.mark.gpu
def test_real_cuda_two_client_requests_match_direct_generation_without_model_copies(gpu_model_selection):
    from onyx_cuda.model import load_model_pair
    from onyx_cuda.speculative import generate_speculative

    pair = load_model_pair(selection=gpu_model_selection)
    payload = {
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with CUDA ready."},
        ],
        "max_tokens": 4,
    }

    with TestClient(create_app(engine=pair, gamma=2)) as client:
        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(
                executor.map(
                    lambda _index: client.post("/v1/chat/completions", json=payload),
                    range(2),
                )
            )
        registered = client.app.state.engines[MODEL_ID]

    assert registered is pair
    assert registered.draft.model is pair.draft.model
    assert registered.target.model is pair.target.model
    request = ChatCompletionRequest.model_validate(payload)
    arguments = prepare_generation(request, pair, gamma=2)
    direct = generate_speculative(**arguments)
    expected = pair.target.tokenizer.decode(direct.token_ids, skip_special_tokens=True)

    for response in responses:
        assert response.status_code == 200
        body = response.json()
        assert body["choices"][0]["message"]["content"] == expected
        assert body["choices"][0]["finish_reason"] == (
            "stop" if direct.finish_reason == "eos" else direct.finish_reason
        )
        assert body["usage"] == {
            "prompt_tokens": len(arguments["prompt_token_ids"]),
            "completion_tokens": len(direct.token_ids),
            "total_tokens": len(arguments["prompt_token_ids"]) + len(direct.token_ids),
        }


@pytest.mark.gpu
def test_real_cuda_text_stop_ends_non_streaming_generation_early(gpu_model_selection):
    from onyx_cuda.model import load_model_pair
    from onyx_cuda.speculative import generate_speculative

    pair = load_model_pair(selection=gpu_model_selection)
    payload = {
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Write the numbers one through ten, separated by commas."},
        ],
        "max_tokens": 64,
    }
    request = ChatCompletionRequest.model_validate(payload)
    arguments = prepare_generation(request, pair)
    direct = generate_speculative(**arguments)
    full = pair.target.tokenizer.decode(direct.token_ids, skip_special_tokens=True)
    # A stop taken from the middle of the model's own output must end inference there.
    stop = full[len(full) // 2:len(full) // 2 + 3]
    assert stop.strip() and len(direct.token_ids) > 8
    expected = server.truncate_at_stop(full, [stop])

    with TestClient(create_app(engine=pair)) as client:
        for _ in range(2):  # The draft graph cache must be reusable after a text stop.
            stopped = client.post("/v1/chat/completions", json={**payload, "stop": [stop]})
            assert stopped.status_code == 200
            body = stopped.json()
            assert body["choices"][0]["message"]["content"] == expected
            assert body["choices"][0]["finish_reason"] == "stop"
            assert body["usage"]["completion_tokens"] < len(direct.token_ids)
            streamed = client.post("/v1/chat/completions",
                                   json={**payload, "stop": [stop], "stream": True})
            chunks = [json.loads(item) for item in _parse_sse(streamed.text)[:-1]]
            assert not any("error" in chunk for chunk in chunks)
            assert "".join(chunk["choices"][0]["delta"].get("content") or "" for chunk in chunks) == expected
            unstopped = client.post("/v1/chat/completions", json=payload)
            assert unstopped.json()["choices"][0]["message"]["content"] == full


@pytest.mark.gpu
def test_real_uvicorn_api_phase_gate(monkeypatch, gpu_model_selection):
    import gc
    import socket
    import time

    import torch
    import uvicorn
    from onyx_cuda.model import load_model_pair
    from onyx_cuda.speculative import generate_speculative

    pair = load_model_pair(selection=gpu_model_selection)
    assert pair.draft is not None
    app = create_app(engine=pair)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    server.install_signal_handlers = lambda: None
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    # Default graph recovery preparation takes about 45 seconds on the validated GPU.
    deadline = time.time() + 180
    while not server.started:
        assert thread.is_alive()
        assert time.time() < deadline
        time.sleep(0.05)

    payload = {
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with CUDA ready."},
        ],
        "max_tokens": 4,
    }
    schema = {
        "type": "object",
        "properties": {"content": {"enum": ["CUDA ready", "Ready"]}},
        "required": ["content"],
    }

    def settled_allocations():
        # Reading the HTTP body can finish before Uvicorn releases its request
        # task and the executor drops the completed result (including its KV cache).
        # Wait for both owners before asserting retained, rather than transient, memory.
        deadline = time.monotonic() + 30
        while server.server_state.tasks:
            assert time.monotonic() < deadline, "HTTP request did not finish cleanup"
            time.sleep(0.01)

        def measure():
            gc.collect()
            torch.cuda.synchronize()
            return torch.cuda.memory_allocated()

        return app.state.inference_executor.submit(measure).result(timeout=30)

    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=180) as client:
            root = client.get("/")
            models = client.get("/v1/models")
            assert root.status_code == 200
            assert root.json()["status"] == "ok"
            assert "/v1/chat/completions" in root.json()["endpoints"]
            from onyx_cuda.replay_backend import _auto_unsupported_reason
            replay = root.json()["replay_backend"]
            assert replay["requested"] == "auto"
            reason = _auto_unsupported_reason(pair.target.model)
            assert replay["active"] == ("scalar" if reason else "graph")
            assert replay.get("reason") == reason
            assert [item["id"] for item in models.json()["data"]] == [MODEL_ID]
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={**payload, "top_p": 0},
                ).status_code
                == 422
            )
            unknown = client.post(
                "/v1/chat/completions",
                json={**payload, "model": "missing"},
            )
            assert unknown.status_code == 400
            assert "missing" in unknown.json()["detail"]

            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            warmup = client.post("/v1/chat/completions", json=payload)
            assert warmup.status_code == 200
            baseline = settled_allocations()
            torch.cuda.reset_peak_memory_stats()
            allocated = []
            for _ in range(3):
                repeated = client.post("/v1/chat/completions", json=payload)
                assert repeated.status_code == 200
                allocated.append(settled_allocations())
            peak = torch.cuda.max_memory_allocated()
            assert allocated == [baseline, baseline, baseline]

            body = warmup.json()
            request = ChatCompletionRequest.model_validate(payload)
            arguments = prepare_generation(request, pair)
            direct = generate_speculative(**arguments)
            expected = pair.target.tokenizer.decode(direct.token_ids, skip_special_tokens=True)
            assert app.state.engines[MODEL_ID] is pair
            assert body["choices"][0]["message"]["content"] == expected
            assert body["choices"][0]["finish_reason"] == (
                "stop" if direct.finish_reason == "eos" else direct.finish_reason
            )

            streamed = client.post("/v1/chat/completions", json={**payload, "stream": True})
            assert streamed.status_code == 200
            assert streamed.headers["content-type"].startswith("text/event-stream")
            payloads = _parse_sse(streamed.text)
            assert payloads[-1] == "[DONE]"
            chunks = [json.loads(item) for item in payloads[:-1]]
            text = "".join(
                chunk["choices"][0]["delta"]["content"]
                for chunk in chunks
                if chunk["choices"][0]["delta"].get("content")
            )
            finished = [
                chunk for chunk in chunks if chunk["choices"][0]["finish_reason"] is not None
            ]
            assert text == expected
            assert len(finished) == 1
            assert finished[0]["choices"][0]["finish_reason"] == ("stop" if direct.finish_reason == "eos" else direct.finish_reason)

            # The second sample cannot proceed until the HTTP client sees content.
            # A response that buffers generation deadlocks here and fails the timeout.
            import onyx_cuda.generation as generation_module

            content_received = threading.Event()
            sample_calls = []
            select = generation_module.TokenSampler.select

            def gated_sample(*args, **kwargs):
                if len(sample_calls) == 1:
                    assert content_received.wait(10), "Sampled content was buffered"
                sample_calls.append(1)
                return select(*args, **kwargs)

            try:
                with monkeypatch.context() as patch:
                    patch.setattr(generation_module.TokenSampler, "select", gated_sample)
                    with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        json={
                            **payload,
                            "max_tokens": 8,
                            "temperature": 0.8,
                            "seed": 42,
                            "regex": "CUDA Ready",
                            "stream": True,
                        },
                    ) as streamed_sample:
                        assert streamed_sample.status_code == 200
                        sampled_text = ""
                        sampled_finish = None
                        for line in streamed_sample.iter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            chunk = json.loads(line[6:])
                            assert "error" not in chunk
                            choice = chunk["choices"][0]
                            content = choice["delta"].get("content")
                            if content:
                                sampled_text += content
                                content_received.set()
                            if choice["finish_reason"] is not None:
                                sampled_finish = choice["finish_reason"]
                        assert content_received.is_set()
                        assert len(sample_calls) > 1
                        assert sampled_text == "CUDA Ready"
                        assert sampled_finish == "stop"
            finally:
                content_received.set()

            sampled = client.post(
                "/v1/chat/completions",
                json={**payload, "temperature": 0.8, "top_p": 0.9},
            )
            stopped = client.post(
                "/v1/chat/completions",
                json={**payload, "stop": [" Ready"]},
            )
            regex = client.post(
                "/v1/chat/completions",
                json={**payload, "regex": "CUDA Ready", "max_tokens": 8},
            )
            schema_response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "system", "content": "Return compact JSON only."},
                        {
                            "role": "user",
                            "content": "Use no spaces or newlines in the JSON response.",
                        },
                    ],
                    "max_tokens": 32,
                    "json_schema": schema,
                },
            )
            many = client.post("/v1/chat/completions", json={**payload, "n": 2})
            for response in (sampled, stopped, regex, schema_response, many):
                assert response.status_code == 200
                assert response.json()["choices"][0]["finish_reason"] in {
                    "stop",
                    "length",
                }
            assert regex.json()["choices"][0]["message"]["content"] == "CUDA Ready"
            json.loads(schema_response.json()["choices"][0]["message"]["content"])
            unsupported = client.post(
                "/v1/chat/completions",
                json={
                    **payload,
                    "json_schema": {
                        "type": "object",
                        "properties": {"age": {"type": "integer", "multipleOf": 2}},
                    },
                },
            )
            assert unsupported.status_code == 400
            assert "unsupported keyword 'multipleOf'" in unsupported.json()["detail"]

            # Permanent GPU/API regression: raw UTF-8 and surrogate-pair-sized characters.
            unicode_schema = {"type": "string", "enum": ["é🚀"], "minLength": 2, "maxLength": 2}
            unicode_payload = {
                **payload,
                "max_tokens": 32,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "unicode", "schema": unicode_schema, "strict": True},
                },
            }
            from jsonschema import Draft202012Validator

            for temperature in (0.0, 0.8):
                for stream in (False, True):
                    response = client.post(
                        "/v1/chat/completions",
                        json={
                            **unicode_payload,
                            "temperature": temperature,
                            "stream": stream,
                        },
                    )
                    assert response.status_code == 200
                    if stream:
                        events = _parse_sse(response.text)
                        chunks = [json.loads(event) for event in events[:-1]]
                        assert events[-1] == "[DONE]"
                        assert not any("error" in chunk for chunk in chunks)
                        output = "".join(
                            chunk["choices"][0]["delta"].get("content") or "" for chunk in chunks
                        )
                        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
                    else:
                        output = response.json()["choices"][0]["message"]["content"]
                    value = json.loads(output)
                    assert value == "é🚀"
                    Draft202012Validator(unicode_schema).validate(value)
            for temperature in (0.0, 0.8):
                for stream in (False, True):
                    exhausted = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": payload["messages"],
                            "max_completion_tokens": 1,
                            "temperature": temperature,
                            "stream": stream,
                            "seed": 42,
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "unicode",
                                    "schema": unicode_schema,
                                    "strict": True,
                                },
                            },
                        },
                    )
                    assert exhausted.status_code == 200
                    if stream:
                        events = _parse_sse(exhausted.text)
                        assert events[-1] == "[DONE]"
                        chunks = [json.loads(event) for event in events[:-1]]
                        assert not any("error" in chunk for chunk in chunks)
                        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
                    else:
                        assert exhausted.json()["choices"][0]["finish_reason"] == "length"
                        assert exhausted.json()["usage"]["completion_tokens"] == 1
            many_body = many.json()
            assert len(many_body["choices"]) == 2
            assert many_body["usage"]["total_tokens"] == (
                many_body["usage"]["prompt_tokens"] + many_body["usage"]["completion_tokens"]
            )

            with ThreadPoolExecutor(max_workers=2) as executor:
                concurrent = list(
                    executor.map(
                        lambda _index: client.post("/v1/chat/completions", json=payload),
                        range(2),
                    )
                )
            assert [item.status_code for item in concurrent] == [200, 200]
            assert {item.json()["choices"][0]["message"]["content"] for item in concurrent} == {
                expected
            }

            print(f"uvicorn_gate_baseline_allocated={baseline}")
            print(f"uvicorn_gate_peak_allocated={peak}")
            print(f"uvicorn_gate_post_run_allocated={allocated}")
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        assert not thread.is_alive()
        assert app.state.engines == {}
