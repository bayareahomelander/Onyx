import asyncio
import importlib
import json
import sys
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import anyio
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(monkeypatch):
    monkeypatch.delenv("ONYX_API_DOCS", raising=False)
    sys.modules.pop("onyx.server", None)
    server = importlib.import_module("onyx.server")
    calls = []
    closed = []
    metrics = dict(prompt_tokens=2, generated_tokens=3, finish_reason="length")

    # A JSON document, so completed json_schema output passes validation.
    def stream_generate(**kwargs):
        calls.append(kwargs)
        try:
            yield '"abc"', None
            yield "", dict(metrics)
        finally:
            closed.append(True)

    def generate(**kwargs):
        calls.append(kwargs)
        return '"abc"', dict(metrics)

    engine = SimpleNamespace(
        draft_model=object(), tokenizer=SimpleNamespace(
            encode=lambda text: [7, 8], eos_token_id=9),
        generate=generate, stream_generate=stream_generate,
    )
    server._engines = {"onyx-speculative": engine}
    # No lifespan/model loading: exercise the real HTTP and Pydantic layers.
    client = TestClient(server.app)
    yield server, client, engine, calls, closed, metrics
    client.close()
    sys.modules.pop("onyx.server", None)


def payload(**kwargs):
    return {"messages": [{"role": "user", "content": "Hi"}], **kwargs}


@pytest.mark.parametrize("options", [
    {"messages": []}, {"messages": [{"role": "tool", "content": "x"}]},
    {"max_tokens": 0}, {"max_tokens": -1}, {"max_tokens": None}, {"max_tokens": True},
    {"temperature": -1}, {"temperature": 3}, {"temperature": None},
    {"top_p": 0}, {"top_p": 1.1}, {"top_p": None},
    {"n": 0}, {"n": 2}, {"n": None}, {"n": True},
    {"compact_json": True}, {"compact_json": None},
    {"stop": [""]}, {"stop": "END"}, {"stream": None},
    {"regex": "x", "json_schema": {}}, {"unsupported": True},
    {"regex": "x", "stop": ["END"]}, {"json_schema": {}, "stop": ["END"]},
])
def test_invalid_options_fail_before_generation(api, options):
    _, client, _, calls, _, _ = api
    response = client.post("/v1/chat/completions", json=payload(**options))
    assert response.status_code == 422
    assert not calls


def chunks(response):
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"]


@pytest.mark.parametrize("reason", ["length", "stop", "grammar_complete"])
def test_stream_and_collected_contract_match(api, reason):
    if reason != "length":
        pytest.importorskip("onyx._rust")
    _, client, _, calls, closed, metrics = api
    metrics["finish_reason"] = reason
    options = payload(json_schema={}, temperature=0, top_p=0.5,
                      compact_json=False, n=1, max_tokens=3)
    collected = client.post("/v1/chat/completions", json=options).json()
    streamed = client.post("/v1/chat/completions", json={**options, "stream": True})
    events = chunks(streamed)
    assert collected["choices"][0]["finish_reason"] == reason
    assert events[-1]["choices"][0]["finish_reason"] == reason
    assert "".join(e["choices"][0]["delta"].get("content") or "" for e in events) == '"abc"'
    assert calls[0] == calls[1]
    assert calls[0]["json_schema"] == "{}"
    assert calls[0]["stop_tokens"] == [[9]]
    assert calls[0]["temperature"] == 0
    assert closed == [True]


def test_split_stop_closes_generation_and_hides_delimiter(api):
    _, client, engine, _, closed, _ = api
    def stream(**kwargs):
        try:
            yield "answer<EN", None
            yield "D>hidden", None
            pytest.fail("Generation should close at the stop delimiter")
        finally:
            closed.append(True)
    engine.stream_generate = stream
    response = client.post("/v1/chat/completions", json=payload(stream=True, stop=["<END>"]))
    events = chunks(response)
    assert "".join(e["choices"][0]["delta"].get("content") or "" for e in events) == "answer"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    assert closed == [True]


def test_missing_terminal_reason_is_an_error(api):
    _, client, _, _, _, metrics = api
    metrics.pop("finish_reason")
    assert client.post("/v1/chat/completions", json=payload()).status_code == 500
    events = chunks(client.post("/v1/chat/completions", json=payload(stream=True)))
    assert events[-1]["error"]["type"] == "server_error"


def test_unsatisfiable_grammar_is_a_client_error(api):
    _, client, engine, _, closed, _ = api
    message = "Grammar constraint has no valid token continuation"

    def generate(**kwargs):
        raise ValueError(message)

    def stream(**kwargs):
        try:
            yield "a", None
            raise ValueError(message)
        finally:
            closed.append(True)

    engine.generate = generate
    engine.stream_generate = stream
    response = client.post("/v1/chat/completions", json=payload(regex="ab"))
    assert response.status_code == 400
    assert response.json()["detail"] == message
    events = chunks(client.post("/v1/chat/completions", json=payload(regex="ab", stream=True)))
    assert events[-1]["error"] == {"message": message, "type": "invalid_request"}
    assert closed == [True]


def test_documentation_routes_and_compatibility_fields(api, monkeypatch):
    server, client, _, _, _, _ = api
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 404
    schema = client.get("/openapi.json").json()
    properties = schema["components"]["schemas"]["ChatCompletionRequest"]["properties"]
    assert properties["compact_json"]["deprecated"]
    assert properties["n"]["deprecated"]
    monkeypatch.setenv("ONYX_API_DOCS", "0")
    server = importlib.reload(server)
    with_docs_off = TestClient(server.app)
    assert with_docs_off.get("/docs").status_code == 404
    assert with_docs_off.get("/openapi.json").status_code == 200
    with_docs_off.close()



@contextmanager
def serving(server):
    """One event loop for every request, as under uvicorn, without loading models."""
    @asynccontextmanager
    async def no_model_loading(app):
        yield

    server.app.router.lifespan_context = no_model_loading
    with TestClient(server.app) as client:
        yield client


def _post_concurrently(client, bodies):
    threads = [threading.Thread(target=client.post, args=("/v1/chat/completions",),
                                kwargs={"json": body}, daemon=True) for body in bodies]
    for thread in threads:
        thread.start()
        time.sleep(0.02)
    for thread in threads:
        thread.join(10)
    assert not any(thread.is_alive() for thread in threads), "requests did not finish"


def _serialized_engine(engine, metrics, steps=4):
    """Record whether two generations ever run inside the engine at once."""
    active, overlaps, guard = [0], [], threading.Lock()

    def step():
        with guard:
            active[0] += 1
            overlaps.append(active[0] > 1)
        time.sleep(0.05)  # model work on the engine's shared KV caches
        with guard:
            active[0] -= 1

    def stream_generate(**kwargs):
        for _ in range(steps):
            step()
            yield "x", None
        yield "", dict(metrics)

    def generate(**kwargs):
        step()
        return "x", dict(metrics)

    engine.stream_generate, engine.generate = stream_generate, generate
    return overlaps


@pytest.mark.parametrize("streams", [(True, True), (True, False), (False, False)])
def test_requests_never_share_an_engine(api, streams):
    server, _, engine, _, _, metrics = api
    overlaps = _serialized_engine(engine, metrics)
    with serving(server) as client:
        _post_concurrently(client, [payload(stream=stream) for stream in streams])
    assert overlaps and not any(overlaps)


def test_waiting_requests_do_not_starve_the_owning_stream(api):
    server, _, engine, _, _, metrics = api
    overlaps = _serialized_engine(engine, metrics)
    with serving(server) as client:
        # With one worker thread, a request blocking a thread while it waits for
        # the engine would leave the owning stream no thread for its next chunk.
        client.portal.call(lambda: setattr(
            anyio.to_thread.current_default_thread_limiter(), "total_tokens", 1))
        _post_concurrently(client, [payload(stream=True), payload(), payload()])
    assert overlaps and not any(overlaps)


def test_lazy_engine_loads_once_under_concurrent_requests(api):
    server, _, engine, _, _, _ = api
    loads = []

    def load_models():
        loads.append(True)
        time.sleep(0.1)
        engine.draft_model = object()

    engine.draft_model, engine.load_models = None, load_models
    with serving(server) as client:
        _post_concurrently(client, [payload(), payload(stream=True)])
    assert loads == [True]


def test_generation_does_not_block_the_event_loop(api):
    server, _, engine, _, _, metrics = api
    started, release, order = threading.Event(), threading.Event(), []

    def generate(**kwargs):
        started.set()
        release.wait(5)
        order.append("generation")
        return "x", dict(metrics)

    engine.generate = generate
    with serving(server) as client:
        request = threading.Thread(target=client.post, args=("/v1/chat/completions",),
                                   kwargs={"json": payload()})
        request.start()
        assert started.wait(5)
        assert client.get("/").status_code == 200
        order.append("root")
        release.set()
        request.join()
    assert order == ["root", "generation"]


@pytest.mark.parametrize("abandon", ["close", "disconnect"])
def test_abandoned_stream_closes_generation_before_releasing_engine(api, abandon):
    server, _, engine, _, closed, _ = api

    def stream_generate(**kwargs):
        try:
            while True:
                yield "x", None
        finally:
            closed.append(True)

    engine.stream_generate = stream_generate
    request = server.ChatCompletionRequest(**payload(stream=True))

    async def scenario():
        lock = server.engine_lock(request.model)
        stream = server.exclusive_stream(request, engine)
        if abandon == "close":
            await stream.__anext__()  # role
            await stream.__anext__()  # content: generation owns the engine
            assert lock.locked()
            await stream.aclose()
        else:
            # Starlette cancels the response through a task group on disconnect;
            # that cancellation is redelivered at every await until the scope ends.
            produced = anyio.Event()

            async def respond():
                sent = 0
                async for _ in stream:
                    sent += 1
                    if sent == 2:  # role, then content: generation owns the engine
                        produced.set()

            async with anyio.create_task_group() as responses:
                responses.start_soon(respond)
                await produced.wait()
                assert lock.locked()
                responses.cancel_scope.cancel()
        assert closed == [True]
        assert not lock.locked()

    asyncio.run(scenario())


def message(content="Hi"):
    return {"role": "user", "content": content}


@pytest.mark.parametrize("options", [
    {"stop": []}, {"regex": "x", "stop": []}, {"json_schema": {}, "stop": []},
    {"stop": ["a", "b", "c", "d", "e"]}, {"max_tokens": 4097},
    {"messages": [message()] * 129},
    {"messages": [message("x" * 32769)]},
    {"messages": [message("x" * 16384), message("x" * 16385)]},
], ids=["empty-stop", "empty-stop-regex", "empty-stop-json", "five-stops", "max-tokens",
        "messages", "characters", "characters-in-total"])
def test_request_bounds_fail_before_generation(api, options):
    _, client, _, calls, _, _ = api
    response = client.post("/v1/chat/completions", json=payload(**options))
    assert response.status_code == 422
    assert not calls


def test_requests_at_the_bounds_are_served(api):
    _, client, _, calls, _, _ = api
    options = payload(messages=[message("x" * 256)] * 128, max_tokens=4096,
                      stop=["a", "b", "c", "d"])
    assert client.post("/v1/chat/completions", json=options).status_code == 200
    assert calls[-1]["max_tokens"] == 4096
    assert client.post("/v1/chat/completions", json=payload(regex="x", stop=None)).status_code == 200


def test_bounds_follow_the_environment(api, monkeypatch):
    server, _, engine, calls, _, _ = api
    for variable, value in [("ONYX_MAX_OUTPUT_TOKENS", "8"), ("ONYX_MAX_MESSAGES", "2"),
                            ("ONYX_MAX_PROMPT_CHARS", "5"), ("ONYX_MAX_STOP_SEQUENCES", "1")]:
        monkeypatch.setenv(variable, value)
    server = importlib.reload(server)
    server._engines = {"onyx-speculative": engine}
    client = TestClient(server.app)
    # The default max_tokens never exceeds the configured limit.
    assert client.post("/v1/chat/completions", json=payload()).status_code == 200
    assert calls[-1]["max_tokens"] == 8
    for options in [{"max_tokens": 9}, {"messages": [message()] * 3},
                    {"messages": [message("x" * 6)]}, {"stop": ["a", "b"]}]:
        assert client.post("/v1/chat/completions", json=payload(**options)).status_code == 422
    assert client.post("/v1/chat/completions", json=payload(
        max_tokens=8, messages=[message("xx"), message("yyy")], stop=["a"])).status_code == 200
    client.close()


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "", "eight", "８"])
def test_invalid_limit_settings_fail_at_startup(api, monkeypatch, value):
    server = api[0]
    monkeypatch.setenv("ONYX_MAX_ACTIVE_REQUESTS", value)
    with pytest.raises(ValueError, match="ONYX_MAX_ACTIVE_REQUESTS must be a positive integer"):
        server.resolve_service_limits()


def test_requests_beyond_capacity_are_rejected_until_one_finishes(api, monkeypatch):
    server, _, engine, _, _, metrics = api
    monkeypatch.setenv("ONYX_MAX_ACTIVE_REQUESTS", "1")
    server = importlib.reload(server)
    server._engines = {"onyx-speculative": engine}
    started, release, streamed = threading.Event(), threading.Event(), []

    def stream_generate(**kwargs):
        started.set()
        release.wait(5)
        yield "x", None
        yield "", dict(metrics)

    engine.stream_generate = stream_generate
    with serving(server) as client:
        # A stream holds its capacity until it has finished.
        stream = threading.Thread(target=lambda: streamed.append(
            client.post("/v1/chat/completions", json=payload(stream=True))))
        stream.start()
        assert started.wait(5)
        rejected = client.post("/v1/chat/completions", json=payload())
        assert client.get("/v1/models").status_code == 200
        release.set()
        stream.join(5)
        served = client.post("/v1/chat/completions", json=payload())
    assert rejected.status_code == 429
    assert rejected.headers["retry-after"] == "1"
    assert streamed[0].status_code == 200 and chunks(streamed[0])[-1]["choices"][0]["finish_reason"]
    assert served.status_code == 200


def serve_output(engine, metrics, text):
    def stream_generate(**kwargs):
        yield text, None
        yield "", dict(metrics)

    engine.stream_generate = stream_generate
    engine.generate = lambda **kwargs: (text, dict(metrics))


OBJECT = {"type": "object", "properties": {"a": {"type": "integer"}}}


@pytest.mark.parametrize("text, reason, valid", [
    ('{"a": 1}', "grammar_complete", True),
    ('{"a": 1}', "stop", True),
    ('{"a": 1', "length", True),  # a spent budget may cut JSON short
    ('{"a": 1', "stop", False),
    ('{"a": "1"}', "grammar_complete", False),  # valid JSON, wrong type
])
def test_completed_json_output_is_validated(api, text, reason, valid):
    pytest.importorskip("onyx._rust")
    _, client, engine, _, _, metrics = api
    metrics["finish_reason"] = reason
    serve_output(engine, metrics, text)
    options = payload(json_schema=OBJECT)

    collected = client.post("/v1/chat/completions", json=options)
    events = chunks(client.post("/v1/chat/completions", json={**options, "stream": True}))

    if valid:
        assert collected.json()["choices"][0]["message"]["content"] == text
        assert events[-1]["choices"][0]["finish_reason"] == reason
    else:
        assert collected.status_code == 500
        assert collected.json() == {"detail": "Internal server error"}
        assert events[-1] == {"error": {"message": "Internal server error", "type": "server_error"}}
        assert not any(event.get("choices", [{}])[0].get("finish_reason") for event in events)


def test_unexpected_failures_do_not_leak_details(api):
    _, client, engine, _, _, _ = api
    secret = "model cache at /Users/someone/private"

    def fail(**kwargs):
        raise RuntimeError(secret)

    def fail_streaming(**kwargs):
        yield "partial", None
        raise RuntimeError(secret)

    engine.generate, engine.stream_generate = fail, fail_streaming
    collected = client.post("/v1/chat/completions", json=payload())
    streamed = client.post("/v1/chat/completions", json=payload(stream=True))
    assert collected.status_code == 500
    assert collected.json() == {"detail": "Internal server error"}
    assert chunks(streamed)[-1] == {"error": {"message": "Internal server error", "type": "server_error"}}
    assert secret not in collected.text + streamed.text


def test_lazy_model_load_value_error_is_a_server_error(api):
    _, client, engine, _, _, _ = api
    detail = "Tokenizer mismatch: token ID 1 is 'a' for the draft but 'b' for the target"

    def fail_load():
        raise ValueError(detail)

    engine.draft_model, engine.load_models = None, fail_load
    collected = client.post("/v1/chat/completions", json=payload())
    streamed = client.post("/v1/chat/completions", json=payload(stream=True))
    assert collected.status_code == 500
    assert collected.json() == {"detail": "Internal server error"}
    assert chunks(streamed)[-1] == {"error": {"message": "Internal server error", "type": "server_error"}}
    assert detail not in collected.text + streamed.text
