"""Draft graph decoding: selection, static-cache ownership, fallback, and exact output."""
import gc
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers.cache_utils import DynamicCache

import onyx_cuda.draft_backend as draft_backend
import onyx_cuda.speculative as speculative_module
from onyx_cuda.draft_backend import (GraphDraftBackend, close_draft_backend, draft_backend_status,
                                     prepare_draft_backend, resolve_draft_backend)


def test_backend_selection_and_unsupported_model(monkeypatch):
    assert resolve_draft_backend() == "graph"
    monkeypatch.setenv("ONYX_DRAFT_BACKEND", "eager")
    assert resolve_draft_backend() == "eager"
    assert resolve_draft_backend("graph") == "graph"
    with pytest.raises(ValueError, match="eager or graph"):
        resolve_draft_backend("automatic")
    model = SimpleNamespace()
    configuration = prepare_draft_backend(model)
    assert configuration["active"] == "eager" and "Qwen2 or Qwen3" in configuration["reason"]
    assert not hasattr(model, "_onyx_draft_backend")
    assert prepare_draft_backend(None, "eager")["active"] == "eager"
    close_draft_backend(model)


def test_setup_reuse_capacity_and_status(monkeypatch):
    instances = []
    class Backend:
        def __init__(self, model, capacity):
            self.capacity, self.closed, self.setup_seconds = capacity, False, 2
            instances.append(self)
        def close(self):
            self.closed = True
    monkeypatch.setattr(draft_backend, "_unsupported_reason", lambda model: None)
    monkeypatch.setattr(draft_backend, "GraphDraftBackend", Backend)
    model = SimpleNamespace()
    configuration = prepare_draft_backend(model, capacity=4096)
    assert configuration == {"requested": "graph", "active": "graph", "capacity": 4096, "setup_seconds": 2}
    assert prepare_draft_backend(model, capacity=2048)["capacity"] == 4096 and len(instances) == 1
    assert prepare_draft_backend(model, capacity=8192)["capacity"] == 8192
    assert instances[0].closed and len(instances) == 2
    assert draft_backend_status(model, configuration)["active"] == "graph"
    instances[1].closed = True
    assert draft_backend_status(model, configuration)["active"] == "eager"
    assert prepare_draft_backend(model, "eager")["active"] == "eager"
    assert not hasattr(model, "_onyx_draft_backend")


def _cpu_backend(monkeypatch, capacity=512):
    """A backend whose graphs record their inputs, for CPU checks of cache bookkeeping."""
    class Event:
        def record(self, stream): pass
        def synchronize(self): pass
    stream = SimpleNamespace(wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    backend = GraphDraftBackend.__new__(GraphDraftBackend)
    backend.device = torch.device("cpu")
    backend.capacity, backend.kv_heads, backend.head_dim, backend.layer_count = capacity, 2, 4, 1
    backend._lock, backend._owner, backend._event, backend.closed = threading.RLock(), None, None, False
    chunks = capacity // 256
    backend._layers = [{"keys": torch.zeros((chunks, 2, 256, 4), dtype=torch.float16),
                        "values": torch.zeros((chunks, 2, 256, 4), dtype=torch.float16)}]
    backend._ids = {width: torch.zeros((width,), dtype=torch.long) for width in (1, 2)}
    backend._positions = {width: torch.zeros((width,), dtype=torch.long) for width in (1, 2)}
    backend._offsets = {width: torch.arange(width) for width in (1, 2)}
    replays = []
    class Graph:
        def __init__(self, width, chunks):
            self.width, self.chunks = width, chunks
        def replay(self):
            positions = backend._positions[self.width]
            replays.append((self.chunks, backend._ids[self.width].tolist(), positions.tolist()))
            backend._graphs[self.width, self.chunks][1].copy_(positions[:, None].expand(-1, 8))
    backend._graphs = {(width, c): (Graph(width, c), torch.zeros((width, 8)))
                       for width in (1, 2) for c in range(1, chunks + 1)}
    return backend, replays


def test_static_cache_copy_positions_ownership_and_capacity(monkeypatch):
    backend, replays = _cpu_backend(monkeypatch)
    keys = torch.arange(300 * 8, dtype=torch.float16).view(1, 2, 300, 4)
    kv = DynamicCache()
    kv.update(keys, -keys, 0)
    cache = backend.start(kv, 400)
    assert cache is not None and cache.length == 300
    assert torch.equal(backend._layers[0]["keys"][1, :, :44], keys[0, :, 256:300])
    assert torch.equal(backend._layers[0]["values"][0], -keys[0, :, :256])
    assert backend.start(kv, 400) is None
    logits = cache.extend(None, torch.tensor([[7, 8]]))
    assert logits.shape == (1, 2, 8) and cache.length == 302
    assert replays == [(2, [7, 8], [300, 301])]  # One two-token step.
    assert logits[0, :, 0].tolist() == [300, 301]
    cache.crop(255)
    cache.extend(None, torch.tensor([[3, 4]]))  # Spanning chunks uses the second token's graph.
    cache.crop(256)
    cache.extend(None, torch.tensor([[9]]))
    cache.crop(10)
    logits = cache.extend(None, torch.tensor([[5, 6, 7]]))  # A pair, then one token.
    assert replays[1:] == [(2, [3, 4], [255, 256]), (2, [9], [256]), (1, [5, 6], [10, 11]), (1, [7], [12])]
    assert logits.shape == (1, 3, 8) and logits[0, :, 0].tolist() == [10, 11, 12]
    last = cache.extend(None, torch.tensor([[1, 2]]), last_only=True)
    assert last.shape == (1, 8) and last[0, 0].item() == 14
    cache.crop(13)
    tok = cache.extend_token(None, torch.tensor([[1, 2]]))
    assert tok.shape == (1,) and tok.item() == 0 and cache.length == 15
    cache.crop(13)
    with pytest.raises(ValueError, match="between 0 and"):
        cache.crop(14)
    cache.extend(None, torch.zeros((1, 498), dtype=torch.long))
    assert cache.length == 511 and replays[-1] == (2, [0, 0], [509, 510])
    with pytest.raises(ValueError, match="capacity"):
        cache.extend(None, torch.tensor([[1, 2]]))
    cache.release()
    with pytest.raises(RuntimeError, match="no longer active"):
        cache.extend(None, torch.tensor([[1]]))
    assert backend.start(kv, backend.capacity + 1) is None
    abandoned = backend.start(kv, 512)
    assert abandoned is not None
    del abandoned
    gc.collect()
    assert backend.start(kv, 512) is not None


@pytest.mark.parametrize("available", [True, False])
def test_speculation_uses_graph_cache_and_always_releases_it(monkeypatch, available):
    from test_speculative import ScriptedCache
    released = []
    graph_cache = ScriptedCache([2, 9, 9, 9])
    graph_cache.release = lambda: released.append(True)
    fallback_cache = ScriptedCache([2, 9, 9, 9])
    requests = []
    class Backend:
        def start(self, past_key_values, required_length):
            requests.append((past_key_values, required_length))
            return graph_cache if available else None
    draft_model = SimpleNamespace(_onyx_draft_backend=Backend())
    target_model = object()

    def scripted_prefill(model, prompt_token_ids):
        cache = fallback_cache if model is draft_model else ScriptedCache([2, 3, 3, 3])
        logits = torch.full((1, 16), -1.0)
        logits[0, 1] = 0
        return SimpleNamespace(logits=logits, past_key_values=cache, token_id=torch.tensor([1]))

    monkeypatch.setattr(speculative_module, "prefill", scripted_prefill)
    monkeypatch.setattr(speculative_module.CacheState, "from_prefill",
                        classmethod(lambda cls, cache, device: cache))
    result = speculative_module.generate_speculative(draft_model, target_model, [0] * 4, 3, 2, [15])
    assert result.token_ids == [1, 2, 3]
    assert requests == [(fallback_cache, 7)]
    assert released == ([True] if available else [])
    assert (graph_cache if available else fallback_cache).inputs[:1] == [1]

    events = speculative_module.generate_speculative_events(draft_model, target_model, [0] * 4, 3, 2, [15])
    next(events)
    events.close()
    # The draft cache starts after the first token, so none was acquired yet.
    assert len(requests) == 1 and released == ([True] if available else [])

    events = speculative_module.generate_speculative_events(draft_model, target_model, [0] * 4, 3, 2, [15])
    next(events), next(events)
    events.close()
    assert released == ([True, True] if available else [])


@pytest.mark.gpu
def test_graph_draft_tracks_eager_draft_with_exact_rollback(record_model_revision):
    from onyx_cuda.cache import CacheState
    from onyx_cuda.model import load_model
    from onyx_cuda.prefill import prefill
    from onyx_cuda.revisions import MODEL_REVISIONS

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    loaded = load_model(model_id, revision=MODEL_REVISIONS[model_id])
    record_model_revision(model_id, loaded)
    model = loaded.model
    configuration = prepare_draft_backend(model, capacity=1024)
    if configuration["active"] != "graph":
        pytest.skip(configuration["reason"])
    assert configuration["capacity"] == 1024
    backend = model._onyx_draft_backend
    try:
        # Longer than one 256-token chunk, so attention spans chunks.
        prompt = loaded.tokenizer("Explain how a KV cache speeds up decoding. " * 30)["input_ids"]
        assert 256 < len(prompt) < 512
        with torch.inference_mode():
            first = prefill(model, prompt)
            eager = CacheState.from_prefill(first.past_key_values, first.logits.device)
            tokens, reference = [first.token_id.item()], []
            for _ in range(48):
                row = eager.extend(model, torch.tensor([[tokens[-1]]], device="cuda"))[0]
                reference.append(row)
                tokens.append(row.argmax(-1).item())
            reference = torch.cat(reference)
            del eager, first
            cache = backend.start(prefill(model, prompt).past_key_values, len(prompt) + 64)
            assert cache is not None and cache.length == len(prompt)
            assert backend.start(prefill(model, prompt).past_key_values, len(prompt) + 64) is None
            # A multi-token extend runs two-token steps; compare single steps too.
            singles = torch.cat([cache.extend(model, torch.tensor([[t]], device="cuda"))[0]
                                 for t in tokens[:48]])
            cache.crop(len(prompt))
            rows = cache.extend(model, torch.tensor([tokens[:48]], device="cuda"))[0]
            assert rows.shape == singles.shape == reference.shape and cache.length == len(prompt) + 48
            # Draft arithmetic differs slightly from the ordinary forward; it only proposes.
            for computed in (singles, rows):
                assert (computed.argmax(-1) == reference.argmax(-1)).float().mean().item() >= 0.95
                assert (computed.float() - reference.float()).abs().max().item() < 1.0
            # Rollback reproduces rows exactly when re-decoded with the same pairing.
            cache.crop(len(prompt) + 8)
            again = cache.extend(model, torch.tensor([tokens[8:20]], device="cuda"))[0]
            assert torch.equal(again, rows[8:20])
            cache.crop(len(prompt) + 8)
            last_row = cache.extend(model, torch.tensor([tokens[8:10]], device="cuda"), last_only=True)
            assert last_row.shape == (1, reference.shape[-1])
            assert torch.equal(last_row, rows[9:10])
            cache.release()
            assert backend.start(prefill(model, prompt).past_key_values, 1025) is None
            replacement = backend.start(prefill(model, prompt).past_key_values, 1024)
            assert replacement is not None
            del reference, singles, rows, again
    finally:
        close_draft_backend(model)
    assert backend.closed and not hasattr(model, "_onyx_draft_backend")
    with pytest.raises(RuntimeError, match="no longer active"):
        replacement.extend(model, torch.tensor([[tokens[0]]], device="cuda"))


@pytest.mark.gpu
def test_speculation_with_graph_draft_matches_target_only(gpu_model_selection):
    from onyx_cuda.benchmark_corpus import CORPUS
    from onyx_cuda.model import load_model_pair
    from onyx_cuda.prompt import format_prompt
    from onyx_cuda.speculative import generate_speculative
    from onyx_cuda.vocabulary import get_token_byte_vocabulary

    pair = load_model_pair(selection=gpu_model_selection)
    configuration = prepare_draft_backend(pair.draft.model, capacity=4096)
    if configuration["active"] != "graph":
        pytest.skip(configuration["reason"])
    backend = pair.draft.model._onyx_draft_backend
    started = []
    original_start = backend.start
    def start(past_key_values, required_length):
        cache = original_start(past_key_values, required_length)
        started.append(cache is not None)
        return cache
    backend.start = start
    try:
        vocabulary = get_token_byte_vocabulary(pair.target.tokenizer, pair.target.model.config.vocab_size)
        cases = {case["name"]: case for case in CORPUS}
        for name in ("python_function", "extract_cities", "long_context", "apology", "product_code", "object_json"):
            case = cases[name]
            args = dict(draft_model=pair.draft.model, target_model=pair.target.model,
                        prompt_token_ids=format_prompt(pair.target.tokenizer, case["messages"],
                                                       enable_thinking=False).token_ids,
                        max_tokens=min(case["max_tokens"], 160),
                        eos_token_ids=pair.target.tokenizer.eos_token_id)
            if case["regex"] or case["json_schema"]:
                args.update(regex=case["regex"], token_byte_vocabulary=vocabulary,
                            json_schema=json.dumps(case["json_schema"]) if case["json_schema"] else None)
            oracle = generate_speculative(**args, gamma=0)
            started.clear()
            result = generate_speculative(**args, gamma=2)
            assert (result.token_ids, result.finish_reason) == (oracle.token_ids, oracle.finish_reason), name
            assert started and all(started), name
            assert backend._owner is None, name
        # Beyond the static capacity, generation keeps the ordinary draft cache.
        started.clear()
        args["max_tokens"] = 4096
        oracle = generate_speculative(**args, gamma=0)
        result = generate_speculative(**args, gamma=2)
        assert started == [False]
        assert (result.token_ids, result.finish_reason) == (oracle.token_ids, oracle.finish_reason)
    finally:
        del backend.start
        close_draft_backend(pair.draft.model)


def test_resolve_capacity_caps_to_vram_and_handles_tight_memory(monkeypatch):
    config = SimpleNamespace(
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=1024,
        num_hidden_layers=28,
    )
    model = SimpleNamespace(config=config, parameters=lambda: iter([torch.zeros(1)]))
    # On CPU, _resolve_capacity aligns up to _CHUNK without capping.
    assert draft_backend._resolve_capacity(model, 1000, torch.device("cpu")) == 1024

    # On CUDA, 28 layers * 8 kv_heads * 128 * 2 * 2 = 114,688 bytes/token (~112 KiB/tok).
    # With 1.2 GiB free -> budget = min(512 MiB, 200 MiB) = 200 MiB -> floor(200 MiB / 114688 / 256) * 256 = 1792.
    fake_cuda = SimpleNamespace(type="cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (1200 * 1024 * 1024, 22 * 1024**3))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    capped = draft_backend._resolve_capacity(model, 8192, fake_cuda)
    assert capped == 1792

    # When free VRAM cannot hold even one 256-token chunk, prepare_draft_backend stays eager cleanly.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (10 * 1024 * 1024, 22 * 1024**3))
    monkeypatch.setattr(draft_backend, "_unsupported_reason", lambda _m: None)
    cuda_param = SimpleNamespace(device=fake_cuda)
    tight_model = SimpleNamespace(config=config, parameters=lambda: iter([cuda_param]))
    status = prepare_draft_backend(tight_model, "graph", capacity=8192)
    assert status["active"] == "eager"
    assert "VRAM" in status["reason"]


def test_extend_token_and_prob_and_sparse_grammar_token_on_cpu_backend(monkeypatch):
    from onyx_cuda.masking import TokenMask

    backend, replays = _cpu_backend(monkeypatch)
    backend._lm_head_external = True
    backend._cpu_ids = None
    backend._head_prob_graphs = {}
    # Identity lm_head so hidden rows equal logits directly: token 3 = 5.0, token 1 = 1.0, others = -4.0.
    lm_head = SimpleNamespace(weight=torch.eye(8, dtype=torch.float32), bias=None)
    fake_model = SimpleNamespace(lm_head=lm_head)
    backend._model = lambda: fake_model
    backend._logits_out = torch.empty((1, 8), dtype=torch.float32)
    row_logits = torch.tensor([[-4.0, 1.0, -4.0, 5.0, -4.0, -4.0, -4.0, -4.0]], dtype=torch.float32)
    for key, (graph, out) in list(backend._graphs.items()):
        width, _chunks = key
        def make_replay(buf, w):
            def replay():
                buf.copy_(row_logits.expand(w, -1))
            return replay
        graph.replay = make_replay(out, width)
    keys = torch.zeros((1, 2, 10, 4), dtype=torch.float16)
    kv = DynamicCache()
    kv.update(keys, keys, 0)
    cache = backend.start(kv, 256)
    assert cache is not None
    tok, prob = cache.extend_token_and_prob(fake_model, [7])
    assert tok == 3 and 0.95 < prob < 1.0 and cache.length == 11
    # Sparse lm_head selection over {1, 2} picks token 1 with high probability without dense masking.
    blocked = torch.ones(8, dtype=torch.bool)
    blocked[[1, 2]] = False
    mask = TokenMask(blocked, 2, valid_ids=torch.tensor([1, 2], dtype=torch.long), valid_set=frozenset({1, 2}))
    gtok, gprob = cache.extend_grammar_token(fake_model, [3], mask)
    assert gtok == 1 and 0.95 < gprob < 1.0 and cache.length == 12
    cache.release()


@pytest.mark.gpu
def test_graph_draft_supports_qwen3_and_has_zero_cycle_leak(record_model_revision):
    from onyx_cuda.cache import CacheState
    from onyx_cuda.masking import TokenMask
    from onyx_cuda.model import load_model
    from onyx_cuda.prefill import prefill
    from onyx_cuda.revisions import MODEL_REVISIONS

    model_id = "Qwen/Qwen3-0.6B"
    loaded = load_model(model_id, revision=MODEL_REVISIONS[model_id])
    record_model_revision(model_id, loaded)
    model = loaded.model
    q_weight_before = model.model.layers[0].self_attn.q_proj.weight.clone()

    # Warm one cycle to establish steady-state cuBLAS/Triton workspaces, then check zero leak across a second cycle.
    cfg0 = prepare_draft_backend(model, capacity=1024)
    assert cfg0["active"] == "graph", cfg0
    close_draft_backend(model)
    gc.collect()
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()

    cfg = prepare_draft_backend(model, capacity=1024)
    assert cfg["active"] == "graph" and cfg["capacity"] == 1024
    backend = model._onyx_draft_backend
    try:
        # Fused QKV must never mutate model weights.
        assert torch.equal(model.model.layers[0].self_attn.q_proj.weight, q_weight_before)
        prompt = loaded.tokenizer("Explain how speculative decoding works. " * 20)["input_ids"]
        with torch.inference_mode():
            first = prefill(model, prompt)
            eager = CacheState.from_prefill(first.past_key_values, first.logits.device)
            tokens, reference = [first.token_id.item()], []
            for _ in range(24):
                row = eager.extend(model, torch.tensor([[tokens[-1]]], device="cuda"))[0]
                reference.append(row)
                tokens.append(row.argmax(-1).item())
            reference = torch.cat(reference)
            del eager, first, row

            cache = backend.start(prefill(model, prompt).past_key_values, len(prompt) + 64)
            assert cache is not None
            rows = cache.extend(model, torch.tensor([tokens[:24]], device="cuda"))[0]
            assert (rows.argmax(-1) == reference.argmax(-1)).float().mean().item() >= 0.90
            assert (rows.float() - reference.float()).abs().max().item() < 1.0

            # Exact rollback + extend_token_and_prob + sparse extend_grammar_token.
            cache.crop(len(prompt))
            tok, prob = cache.extend_token_and_prob(model, [tokens[0]])
            assert tok == rows[0].argmax(-1).item()
            assert 0.0 < prob <= 1.0

            vocab_size = model.config.vocab_size
            valid_list = sorted({tok, tokens[1], 10, 20})
            blocked = torch.ones(vocab_size, dtype=torch.bool, device="cuda")
            blocked[valid_list] = False
            mask = TokenMask(
                blocked,
                len(valid_list),
                valid_ids=torch.tensor(valid_list, dtype=torch.long, device="cuda"),
                valid_set=frozenset(valid_list),
            )
            cache.crop(len(prompt))
            gtok, gprob = cache.extend_grammar_token(model, [tokens[0]], mask)
            assert gtok in valid_list and 0.0 < gprob <= 1.0
            cache.release()
            del cache, reference, rows, mask, blocked
    finally:
        close_draft_backend(model)
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == alloc_before
    del q_weight_before, loaded, model
    gc.collect()
    torch.cuda.empty_cache()
