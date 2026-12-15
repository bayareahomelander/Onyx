"""Recovery isolation, safe fallback, and explicit graph lifecycle."""
from types import SimpleNamespace

import pytest
import torch

import onyx_cuda.replay_backend as replay_backend_module
from onyx_cuda.replay_backend import prepare_replay_backend, close_replay_backend, resolve_replay_backend
from onyx_cuda.numerics import GreedyCheckpoint


def test_backend_selection_and_unsupported_model(monkeypatch):
    assert resolve_replay_backend() == "auto"
    monkeypatch.setenv("ONYX_REPLAY_BACKEND", "graph")
    assert resolve_replay_backend() == "graph"
    assert resolve_replay_backend("scalar") == "scalar"
    assert resolve_replay_backend("off") == "off"
    with pytest.raises(ValueError, match="auto, scalar, graph, or off"):
        resolve_replay_backend("automatic")
    model = SimpleNamespace()
    assert prepare_replay_backend(model)["active"] == "scalar"
    assert not hasattr(model, "_onyx_replay_backend")
    close_replay_backend(model)


class HistoryCache:
    def __init__(self):
        self.past_key_values = SimpleNamespace(tokens=[8])
        self.attention_mask = torch.ones(1, 1)
        self.cache_position = torch.arange(1)

    @property
    def length(self):
        return len(self.past_key_values.tokens)

    def extend(self, model, ids):
        self.past_key_values.tokens.extend(ids[0].tolist())
        logits = torch.zeros(1, ids.shape[1], 9)
        logits[:, :, 5] = 1
        return logits


@pytest.mark.parametrize("behavior", ["exact", "mismatch", "unsupported"])
def test_chunks_check_prefix_and_rollback_before_scalar_fallback(behavior):
    calls = []
    def extend(cache, ids):
        calls.append(ids.shape[1])
        if behavior == "unsupported":
            return None
        logits = cache.extend(None, ids)
        if behavior == "mismatch":
            logits[:, :, 4] = 2
        return logits
    model = SimpleNamespace(_onyx_replay_backend=SimpleNamespace(extend=extend))
    checkpoint = GreedyCheckpoint(model, [8], None, set())
    cache = HistoryCache()
    initial = torch.zeros(1, 9); initial[:, 5] = 1
    checkpoint.seed(cache, initial)
    output = checkpoint.replay(cache, torch.tensor([[5]]), [5] * 6)
    assert cache.past_key_values.tokens == [8] + [5] * 6
    assert output.argmax(-1).item() == 5
    assert checkpoint.history_tokens == 5
    assert checkpoint.chunked_history_tokens == (5 if behavior == "exact" else 0)
    assert checkpoint.graph_replay_fallbacks == (0 if behavior == "exact" else 1)
    assert calls == ([3, 2] if behavior == "exact" else [3])


def test_bad_prefix_still_raises_after_chunk_fallback():
    model = SimpleNamespace(_onyx_replay_backend=SimpleNamespace(extend=lambda cache, ids: cache.extend(None, ids)))
    checkpoint = GreedyCheckpoint(model, [8], None, set())
    cache = HistoryCache(); initial = torch.zeros(1, 9); initial[:, 5] = 1
    checkpoint.seed(cache, initial)
    with pytest.raises(RuntimeError, match="noncanonical emitted prefix"):
        checkpoint.replay(cache, torch.tensor([[5]]), [5, 4, 5, 5])
    assert checkpoint.graph_replay_fallbacks == 1
    assert checkpoint.cache.past_key_values.tokens == [8, 5]


@pytest.mark.parametrize("history, widths", [
    (0, []), (1, []), (2, [2]), (3, [3]), (4, [3]), (5, [3, 2]),
    (6, [3, 3]), (7, [3, 3]), (8, [8]), (9, [8]), (10, [8, 2]),
    (11, [8, 3]), (12, [8, 3]), (13, [8, 3, 2]), (14, [8, 3, 3]),
    (15, [8, 3, 3]), (16, [8, 8]), (24, [8, 8, 8]),
])
def test_history_blocks_preserve_cache_and_proposal_boundary(history, widths):
    calls = []
    def extend(cache, ids):
        calls.append(ids.shape[1])
        return cache.extend(None, ids)
    model = SimpleNamespace(_onyx_replay_backend=SimpleNamespace(extend=extend))
    checkpoint = GreedyCheckpoint(model, [8], None, set())
    cache = HistoryCache()
    checkpoint.seed(cache, torch.nn.functional.one_hot(torch.tensor([5]), 9).float())
    # The rejected suffix must never enter either the history or proposal cache.
    output = checkpoint.replay(cache, torch.tensor([[5, 4, 4]]), [5] * (history + 1))
    assert calls == widths
    assert cache.past_key_values.tokens == [8] + [5] * (history + 1)
    assert output.shape == (1, 1, 9)
    assert checkpoint.history_tokens == history
    assert checkpoint.chunked_history_tokens == sum(widths)
    assert checkpoint.proposal_tokens == 1
    assert checkpoint.skipped_proposal_tokens == 2
    assert checkpoint.replayed_tokens == history + 1
    assert checkpoint.graph_replay_fallbacks == 0


@pytest.mark.parametrize("committed", [0, 8])
@pytest.mark.parametrize("bad_row", [None, *range(8)])
def test_wide_block_failure_discards_trial_and_preserves_committed_prefix(committed, bad_row):
    calls = []
    def extend(cache, ids):
        calls.append((cache.length, ids.shape[1]))
        logits = cache.extend(None, ids)
        if cache.length == 1 + committed + 8:
            # Even a backend returning None after tentative mutation cannot
            # publish the trial. A mismatch in any row also rejects the block.
            if bad_row is None:
                return None
            logits[:, bad_row, 4] = 2
        return logits
    model = SimpleNamespace(_onyx_replay_backend=SimpleNamespace(extend=extend))
    checkpoint = GreedyCheckpoint(model, [8], None, set())
    cache = HistoryCache()
    checkpoint.seed(cache, torch.nn.functional.one_hot(torch.tensor([5]), 9).float())
    history = committed + 16
    checkpoint.replay(cache, torch.tensor([[5]]), [5] * (history + 1))
    assert calls == ([(1, 8), (9, 8)] if committed else [(1, 8)])
    assert cache.past_key_values.tokens == [8] + [5] * (history + 1)
    assert checkpoint.history_tokens == history
    assert checkpoint.chunked_history_tokens == committed
    assert checkpoint.graph_replay_fallbacks == 1
    assert checkpoint.replay_backend is None


@pytest.mark.parametrize("bad_index", range(18))
def test_wide_history_rejects_corrupt_emitted_and_current_tokens(bad_index):
    model = SimpleNamespace(_onyx_replay_backend=SimpleNamespace(
        extend=lambda cache, ids: cache.extend(None, ids)))
    checkpoint = GreedyCheckpoint(model, [8], None, set())
    cache = HistoryCache()
    checkpoint.seed(cache, torch.nn.functional.one_hot(torch.tensor([5]), 9).float())
    generated = [5] * 18
    generated[bad_index] = 4
    kind = "current token" if bad_index == 17 else "emitted prefix"
    with pytest.raises(RuntimeError, match=f"noncanonical {kind}"):
        checkpoint.replay(cache, torch.tensor([[generated[-1]]]), generated)
    assert checkpoint.cache.past_key_values.tokens == [8] + [5] * bad_index
    assert cache.past_key_values.tokens == [8]


@pytest.mark.parametrize("constrained", [False, True])
def test_scalar_history_without_backend_stays_scalar(constrained, monkeypatch):
    from test_speculative import TrackingGrammar
    class Grammar(TrackingGrammar):
        def get_valid_token_ids(self, state):
            return [4, 5]
    grammar = Grammar({}, set()) if constrained else None
    live = set()
    monkeypatch.setattr("onyx_cuda.numerics.grammar_argmax", lambda logits, valid, **kw: logits.argmax(-1))
    checkpoint = GreedyCheckpoint(None, [8], grammar, live)
    cache = HistoryCache()
    checkpoint.seed(cache, torch.nn.functional.one_hot(torch.tensor([5]), 9).float())
    output = checkpoint.replay(cache, torch.tensor([[5, 4]]), [5] * 18)
    assert cache.past_key_values.tokens == [8] + [5] * 18
    assert checkpoint.history_tokens == 17 and checkpoint.chunked_history_tokens == 0
    assert checkpoint.proposal_tokens == 1 and checkpoint.skipped_proposal_tokens == 1
    checkpoint.commit(cache, torch.tensor([[5, 4]]), 0, output)
    if grammar:
        assert grammar.states[checkpoint.state] == tuple([5] * 18)
        grammar.release_states(list(live))
        assert not grammar.active_states


@pytest.mark.parametrize("behavior", ["exact", "mismatch", "unsupported"])
def test_constrained_history_uses_graphs_and_rolls_back_grammar_states(behavior, monkeypatch):
    from test_speculative import TrackingGrammar

    class Grammar(TrackingGrammar):
        def get_valid_token_ids(self, state):
            assert state in self.states
            return [4, 5]

    grammar = Grammar({}, set())
    live = set()
    calls = []

    def extend(cache, ids):
        calls.append(ids.shape[1])
        if behavior == "unsupported":
            return None
        logits = cache.extend(None, ids)
        if behavior == "mismatch":
            logits[:, 1, 4] = 2
        return logits

    def select(logits, valid, **kw):
        masked = torch.full_like(logits, -torch.inf)
        masked[:, valid] = logits[:, valid]
        return masked.argmax(-1)

    model = SimpleNamespace(_onyx_replay_backend=SimpleNamespace(extend=extend))
    monkeypatch.setattr("onyx_cuda.numerics.grammar_argmax", select)
    checkpoint = GreedyCheckpoint(model, [8], grammar, live)
    cache = HistoryCache()
    checkpoint.seed(cache, torch.nn.functional.one_hot(torch.tensor([5]), 9).float())
    output = checkpoint.replay(cache, torch.tensor([[5, 4]]), [5] * 18)
    assert cache.past_key_values.tokens == [8] + [5] * 18
    assert checkpoint.history_tokens == 17
    if behavior == "exact":
        assert checkpoint.chunked_history_tokens == 16
        assert checkpoint.graph_replay_fallbacks == 0
        assert calls == [8, 8]
    else:
        assert checkpoint.chunked_history_tokens == 0
        assert checkpoint.graph_replay_fallbacks == 1
        assert calls == [8]
    assert checkpoint.proposal_tokens == 1 and checkpoint.skipped_proposal_tokens == 1
    checkpoint.commit(cache, torch.tensor([[5, 4]]), 0, output)
    assert grammar.states[checkpoint.state] == tuple([5] * 18)
    assert len(grammar.active_states) == 1
    grammar.release_states(list(live))
    assert not grammar.active_states


def test_supports_skips_all_ones_reduction_for_unmodified_prefill_mask(monkeypatch):
    from onyx_cuda.cache import CacheState
    from onyx_cuda.replay_backend import GraphReplayBackend
    from transformers.cache_utils import DynamicCache

    kv = DynamicCache()
    keys = torch.zeros(1, 1, 4, 1)
    kv.update(keys, keys.clone(), 0)
    cache = CacheState.from_prefill(kv, torch.device("cpu"))
    backend = GraphReplayBackend.__new__(GraphReplayBackend)
    backend._model = lambda: SimpleNamespace(training=False)
    backend.closed = False
    backend.device = torch.device("cpu")
    ids = torch.ones((1, 2), dtype=torch.long)

    all_calls = []
    original_all = torch.all

    def tracked_all(tensor, *args, **kwargs):
        all_calls.append(True)
        return original_all(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "all", tracked_all)
    assert backend.supports(cache, ids) is True
    assert all_calls == []
    # In-place mutation invalidates the cached version and forces verification.
    cache.attention_mask[0, 0] = 0
    assert backend.supports(cache, ids) is False
    assert all_calls == [True]


def test_multi_recovery_preserves_all_ones_mask_tracking_and_detects_mutation(monkeypatch):
    from contextlib import nullcontext
    from threading import RLock
    from transformers.cache_utils import DynamicCache
    from onyx_cuda.cache import CacheState
    from onyx_cuda.replay_backend import GraphReplayBackend

    class DummyModel:
        training = False

        def __call__(self, *, input_ids, attention_mask, past_key_values, cache_position, use_cache):
            keys = torch.zeros(1, 1, input_ids.shape[1], 2)
            past_key_values.update(keys, keys.clone(), 0)
            logits = torch.full((1, input_ids.shape[1], 9), -10.0)
            logits[:, :, 5] = 1.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    class Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    stream = SimpleNamespace(wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)

    model = DummyModel()
    backend = GraphReplayBackend.__new__(GraphReplayBackend)
    backend._model = lambda: model
    backend._lock = RLock()
    backend._event = None
    backend.closed = False
    backend.device = torch.device("cpu")
    backend.widths = (2, 3, 8)
    backend._stage_bundles = {}

    def fake_call(*, input_ids, past_key_values, cache_position, **kwargs):
        keys = torch.zeros(1, 1, input_ids.shape[1], 2)
        past_key_values.update(keys, keys.clone(), 0)
        logits = torch.full((1, input_ids.shape[1], 9), -10.0)
        logits[:, :, 5] = 1.0
        backend._active_verified = True
        return SimpleNamespace(logits=logits[:, -1, :].clone(), past_key_values=past_key_values)

    monkeypatch.setattr(backend, "_call_stage", fake_call)
    model._onyx_replay_backend = backend

    all_calls = []
    original_all = torch.all

    def tracked_all(tensor, *args, **kwargs):
        all_calls.append(True)
        return original_all(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "all", tracked_all)

    kv = DynamicCache()
    kv.update(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), 0)
    target = CacheState.from_prefill(kv, torch.device("cpu"))
    initial = torch.full((1, 9), -10.0)
    initial[0, 5] = 1.0

    checkpoint = GreedyCheckpoint(model, [8, 8], None, set())
    checkpoint.seed(target, initial)

    # Speculative extend under inference_mode before first recovery must keep tracking.
    with torch.inference_mode():
        target.extend(model, torch.tensor([[5, 5, 5]], dtype=torch.long))
    assert target.has_unmodified_all_ones_mask() is True

    # First recovery: 3 history tokens via graph chunk, then crop + commit.
    batch1 = torch.tensor([[5, 4]], dtype=torch.long)
    logits1 = checkpoint.replay(target, batch1, [5, 5, 5, 5])
    assert target.has_unmodified_all_ones_mask() is True
    target.crop(2 + 4)
    checkpoint.commit(target, batch1, 0, logits1)
    assert checkpoint.cache.has_unmodified_all_ones_mask() is True
    assert all_calls == []
    assert checkpoint.chunked_history_tokens == 3
    assert checkpoint.graph_replay_fallbacks == 0

    # Second recovery after another inference_mode extend: still zero torch.all calls.
    with torch.inference_mode():
        target.extend(model, torch.tensor([[5, 5, 5]], dtype=torch.long))
    batch2 = torch.tensor([[5, 4]], dtype=torch.long)
    logits2 = checkpoint.replay(target, batch2, [5] * 8)
    assert target.has_unmodified_all_ones_mask() is True
    target.crop(2 + 8)
    checkpoint.commit(target, batch2, 0, logits2)
    assert checkpoint.cache.has_unmodified_all_ones_mask() is True
    assert all_calls == []
    assert checkpoint.chunked_history_tokens == 6
    assert checkpoint.graph_replay_fallbacks == 0

    # Mutating the checkpoint's mask (even inside inference_mode) forces torch.all
    # and rejects graph replay, clearing tracking on target_cache.
    with torch.inference_mode():
        checkpoint.cache.attention_mask[0, 0] = 0
    assert checkpoint.cache.has_unmodified_all_ones_mask() is False
    checkpoint.replay(target, torch.tensor([[5]], dtype=torch.long), [5] * 12)
    assert len(all_calls) >= 1
    assert checkpoint.graph_replay_fallbacks == 1
    assert target.has_unmodified_all_ones_mask() is False


@pytest.mark.parametrize(
    "probed_widths, expected_strategy, expected_widths, expected_bmm",
    [
        (frozenset({2, 3, 8, 16}), "bmm", (2, 3, 8, 16), frozenset({2, 3, 8, 16})),
        (frozenset({2, 3, 8}), "bmm", (2, 3, 8), frozenset({2, 3, 8})),
        (frozenset({2, 3}), "stage", (2, 3, 8, 16), frozenset()),
        (frozenset({2}), "stage", (2, 3, 8, 16), frozenset()),
        (frozenset(), "stage", (2, 3, 8, 16), frozenset()),
    ],
)
def test_bmm_width_gating_excludes_unqualified_widths(
    monkeypatch, probed_widths, expected_strategy, expected_widths, expected_bmm
):
    from contextlib import nullcontext
    from onyx_cuda.replay_backend import GraphReplayBackend

    sdpa_seen_widths = []
    built = []
    verified_widths = []

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(replay_backend_module, "_model_family", lambda model: "qwen3")
    monkeypatch.setattr(replay_backend_module, "_probe_bmm_widths", lambda model, device, widths: probed_widths)

    def fake_probe_sdpa(model, device, widths, **kwargs):
        sdpa_seen_widths.append(widths)
        return False

    monkeypatch.setattr(replay_backend_module, "_probe_sdpa_math_bmm", fake_probe_sdpa)
    monkeypatch.setattr(replay_backend_module, "_probe_sdpa_zero_copy", fake_probe_sdpa)

    def fake_build_width(self, model, width):
        use_bmm = width in self._bmm_widths
        built.append((width, use_bmm))
        return {"use_bmm": use_bmm}

    def fake_verify(self, model):
        verified_widths.extend(self.widths)

    monkeypatch.setattr(GraphReplayBackend, "_build_stage_width", fake_build_width)
    monkeypatch.setattr(GraphReplayBackend, "_verify_bitwise", fake_verify)

    class DummyModel:
        def parameters(self):
            return iter([torch.zeros(1)])

    model = DummyModel()
    backend = GraphReplayBackend(model)
    assert backend.strategy == expected_strategy
    assert backend.widths == expected_widths
    assert backend._bmm_widths == expected_bmm
    assert sdpa_seen_widths == [expected_widths, expected_widths]
    assert built == [(w, expected_strategy == "bmm") for w in expected_widths]
    assert verified_widths == list(expected_widths)
    if expected_strategy == "bmm":
        assert all(bundle["use_bmm"] for bundle in backend._stage_bundles.values())
    else:
        assert all(not bundle["use_bmm"] for bundle in backend._stage_bundles.values())


@pytest.mark.parametrize("bad_width", [None, 16, 8])
def test_verify_bitwise_checks_all_enabled_widths_including_16(monkeypatch, bad_width):
    from contextlib import nullcontext
    from transformers.cache_utils import DynamicCache
    from onyx_cuda.replay_backend import GraphReplayBackend, _BitwiseVerificationError

    class DummyModel:
        config = SimpleNamespace(vocab_size=11)

        def __call__(self, *, input_ids, attention_mask, past_key_values, cache_position, use_cache):
            keys = torch.arange(input_ids.shape[1], dtype=torch.float32).reshape(1, 1, input_ids.shape[1], 1)
            past_key_values.update(keys, keys + 1, 0)
            logits = torch.zeros(1, input_ids.shape[1], 11)
            for i, pos in enumerate(cache_position.tolist()):
                logits[0, i, pos % 11] = 2.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    def fake_prefill(model, prompt):
        kv = DynamicCache()
        keys = torch.zeros(1, 1, len(prompt), 1)
        kv.update(keys, keys.clone(), 0)
        return SimpleNamespace(past_key_values=kv, token_id=torch.tensor([3]))

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(replay_backend_module, "prefill", fake_prefill)

    model = DummyModel()
    backend = GraphReplayBackend.__new__(GraphReplayBackend)
    backend.device = torch.device("cpu")
    backend.widths = (2, 3, 8, 16)
    seen_widths = []

    def fake_extend(trial, ids):
        width = ids.shape[1]
        seen_widths.append(width)
        rows = [trial.extend(model, ids[:, i:i + 1]) for i in range(width)]
        out = torch.cat(rows, dim=1)
        if width == bad_width:
            out[0, -1, 0] += 1.0
        return out

    backend.extend = fake_extend
    if bad_width is None:
        backend._verify_bitwise(model)
        assert seen_widths == [2, 3, 8, 16]
    else:
        with pytest.raises(_BitwiseVerificationError):
            backend._verify_bitwise(model)
        assert bad_width in seen_widths


def test_sdpa_probes_cover_long_contexts_up_to_max_graph_context(monkeypatch):
    from onyx_cuda.replay_backend import (
        _MAX_GRAPH_CONTEXT,
        _probe_sdpa_math_bmm,
        _probe_sdpa_zero_copy,
        _sdpa_probe_prefix_lengths,
    )

    prefixes_16 = _sdpa_probe_prefix_lengths((2, 3, 8, 16))
    assert prefixes_16[-1] + 16 == _MAX_GRAPH_CONTEXT
    assert any(p >= 4096 for p in prefixes_16)
    assert any(p % 2 == 1 for p in prefixes_16)

    prefixes_8 = _sdpa_probe_prefix_lengths((2, 3, 8))
    assert prefixes_8[-1] + 8 == _MAX_GRAPH_CONTEXT

    attn = SimpleNamespace(head_dim=4, scaling=0.5, sliding_window=None, num_key_value_groups=2)
    fake_model = SimpleNamespace(
        config=SimpleNamespace(num_attention_heads=2, num_key_value_heads=1, hidden_size=8),
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]),
    )
    monkeypatch.setattr(replay_backend_module, "_model_family", lambda model: "qwen2")

    # Verify both probes actually execute at long contexts (> 128 and up to _MAX_GRAPH_CONTEXT)
    # and reject a mismatch that only appears at long KV lengths.
    observed_math_max_end = 0
    real_sdpa_fwd = replay_backend_module.sdpa_attention_forward

    def fail_long_context(module, q, k, v, attention_mask, **kwargs):
        nonlocal observed_math_max_end
        observed_math_max_end = max(observed_math_max_end, k.shape[2])
        out, weights = real_sdpa_fwd(module, q, k, v, attention_mask, **kwargs)
        if k.shape[2] >= 2048:
            out = out + 1.0
        return out, weights

    def passthrough_sdpa(module, q, k, v, attention_mask, **kwargs):
        nonlocal observed_math_max_end
        observed_math_max_end = max(observed_math_max_end, k.shape[2])
        # Return exact FP32 bmm result on CPU so only the long-context mismatch triggers failure.
        return real_sdpa_fwd(module, q, k, v, attention_mask, **kwargs)

    # First check zero_copy passes all the way to _MAX_GRAPH_CONTEXT on CPU when identical.
    monkeypatch.setattr(replay_backend_module, "sdpa_attention_forward", passthrough_sdpa)
    observed_math_max_end = 0
    assert _probe_sdpa_zero_copy(fake_model, torch.device("cpu"), (2, 3, 8, 16)) is True
    assert observed_math_max_end == _MAX_GRAPH_CONTEXT

    # Now inject a mismatch only for KV lengths >= 2048: both probes must reject it.
    monkeypatch.setattr(replay_backend_module, "sdpa_attention_forward", fail_long_context)
    observed_math_max_end = 0
    assert _probe_sdpa_zero_copy(fake_model, torch.device("cpu"), (2, 3, 8, 16)) is False
    assert observed_math_max_end >= 2048

    # For _probe_sdpa_math_bmm, compute exact reference up to 2048 and diverge at >= 2048.
    def exact_then_diverge_math(module, q, k, v, attention_mask, **kwargs):
        nonlocal observed_math_max_end
        observed_math_max_end = max(observed_math_max_end, k.shape[2])
        s_root = replay_backend_module.math.sqrt(module.scaling)
        qf = q[0].float() * s_root
        kf = k.float().repeat_interleave(2, dim=1)[0].transpose(1, 2) * s_root
        vf = v.float().repeat_interleave(2, dim=1)[0]
        w = torch.bmm(qf, kf)
        p = torch.softmax(w, dim=-1)
        out = torch.bmm(p, vf).transpose(0, 1).unsqueeze(0).half()
        if k.shape[2] >= 2048:
            out = out + 1.0
        return out, None

    monkeypatch.setattr(replay_backend_module, "sdpa_attention_forward", exact_then_diverge_math)
    observed_math_max_end = 0
    assert _probe_sdpa_math_bmm(fake_model, torch.device("cpu"), (2, 3, 8, 16)) is False
    assert observed_math_max_end >= 2048


LIMIT = replay_backend_module._MAX_GRAPH_CONTEXT


@pytest.mark.parametrize("width, length, supported", [
    (1, 1, False), (2, 1, True), (3, 1, True), (4, 1, False),
    (7, 1, False), (8, 1, True), (9, 1, False),
    (8, LIMIT - 8, True), (8, LIMIT - 7, False), (3, LIMIT - 3, True), (2, LIMIT - 2, True),
    (2, LIMIT - 1, False),
])
def test_graph_support_checks_actual_width_and_context(width, length, supported):
    from onyx_cuda.cache import CacheState
    from onyx_cuda.replay_backend import GraphReplayBackend
    from transformers.cache_utils import DynamicCache
    kv = DynamicCache()
    keys = torch.zeros(1, 1, length, 1)
    kv.update(keys, keys.clone(), 0)
    cache = CacheState.from_prefill(kv, torch.device("cpu"))
    backend = GraphReplayBackend.__new__(GraphReplayBackend)
    backend._model = lambda: SimpleNamespace(training=False)
    backend.closed = False
    backend.device = torch.device("cpu")
    ids = torch.ones((1, width), dtype=torch.long)
    assert backend.supports(cache, ids) is supported
    assert not backend.supports(cache, ids.float())
    assert not backend.supports(cache, ids.flatten())
    assert not backend.supports(cache, ids.expand(2, -1))
    backend.device = torch.device("cuda")
    assert not backend.supports(cache, ids)
    backend.device = torch.device("cpu")
    cache.attention_mask[0, 0] = 0
    assert not backend.supports(cache, ids)
    cache.attention_mask[0, 0] = 1
    backend.closed = True
    assert not backend.supports(cache, ids)
    assert cache.length == length and torch.equal(kv.layers[0].keys, keys)


def test_setup_reuse_and_release(monkeypatch):
    import onyx_cuda.replay_backend as replay
    instances = []
    class Backend:
        def __init__(self, model):
            self.closed = False; self.setup_seconds = 3
            instances.append(self)
        def close(self):
            self.closed = True
    monkeypatch.setattr(replay, "_unsupported_reason", lambda model: None)
    monkeypatch.setattr(replay, "GraphReplayBackend", Backend)
    model = SimpleNamespace()
    assert prepare_replay_backend(model)["active"] == "graph"
    assert prepare_replay_backend(model)["setup_seconds"] == 3
    assert len(instances) == 1
    assert prepare_replay_backend(model, "scalar")["active"] == "scalar"
    assert instances[0].closed
    assert not hasattr(model, "_onyx_replay_backend")
    assert prepare_replay_backend(model)["active"] == "graph"
    assert len(instances) == 2 and not instances[-1].closed
    close_replay_backend(model)


def test_auto_self_qualifies_and_falls_back_on_verification_failure(monkeypatch):
    import onyx_cuda.replay_backend as replay

    class Backend:
        strategy = "stage"
        def __init__(self, model):
            self.closed = False
            self.setup_seconds = 3
        def close(self):
            self.closed = True

    monkeypatch.setattr(replay, "_unsupported_reason", lambda model: None)
    monkeypatch.setattr(replay, "GraphReplayBackend", Backend)
    model = SimpleNamespace()
    configuration = prepare_replay_backend(model, "auto")
    assert configuration == {"requested": "auto", "active": "graph", "strategy": "stage", "setup_seconds": 3}
    assert model._onyx_replay_backend.setup_seconds == 3
    close_replay_backend(model)

    emptied = []
    def mismatch(model):
        raise replay._BitwiseVerificationError("graph replay did not match scalar decoding bitwise on this GPU")
    monkeypatch.setattr(replay, "GraphReplayBackend", mismatch)
    monkeypatch.setattr(replay.torch.cuda, "empty_cache", lambda: emptied.append(True))
    fallback = prepare_replay_backend(model, "auto")
    assert fallback == {
        "requested": "auto", "active": "scalar", "setup_seconds": 0.0,
        "reason": "graph replay did not match scalar decoding bitwise on this GPU",
    }
    assert emptied and not hasattr(model, "_onyx_replay_backend")
    with pytest.raises(RuntimeError, match="bitwise"):
        prepare_replay_backend(model, "graph")


def test_off_mode_disables_checkpoint_and_cleans_up():
    model = SimpleNamespace()
    assert prepare_replay_backend(model, "off") == {"requested": "off", "active": "off", "setup_seconds": 0.0}
    assert getattr(model, "_onyx_replay_disabled", False) is True
    checkpoint = GreedyCheckpoint(model, [8], None, set())
    assert checkpoint.disabled is True
    assert checkpoint.replay_backend is None
    cache = HistoryCache()
    checkpoint.seed(cache, torch.zeros(1, 9))
    assert checkpoint.cache is None  # Off mode skips prompt KV snapshot.
    checkpoint.before_forward(torch.tensor([[5, 5, 5, 5]]))
    assert checkpoint.target_is_canonical is True
    assert prepare_replay_backend(model, "scalar") == {"requested": "scalar", "active": "scalar", "setup_seconds": 0.0}
    assert not hasattr(model, "_onyx_replay_disabled")
    prepare_replay_backend(model, "off")
    close_replay_backend(model)
    assert not hasattr(model, "_onyx_replay_disabled")


def test_stage_widths_and_expected_tokens_forwarding():
    calls = []
    class StageFake:
        widths = (2, 3, 8, 16)
        supports_expected_tokens = True
        def extend(self, cache, ids, *, expected_tokens=None, exact_last=False):
            calls.append((ids.shape[1], list(expected_tokens), exact_last))
            return cache.extend(None, ids)

    model = SimpleNamespace(_onyx_replay_backend=StageFake())
    checkpoint = GreedyCheckpoint(model, [8], None, set())
    cache = HistoryCache()
    checkpoint.seed(cache, torch.nn.functional.one_hot(torch.tensor([5]), 9).float())
    checkpoint.replay(cache, torch.tensor([[5]]), [5] * 19)
    assert calls == [(16, [5] * 16, False), (2, [5] * 2, True)]
    assert checkpoint.chunked_history_tokens == 18
    assert checkpoint.graph_replay_fallbacks == 0


def test_auto_keeps_scalar_when_graph_setup_exhausts_memory(monkeypatch):
    import onyx_cuda.replay_backend as replay
    def exhausted(model):
        raise torch.OutOfMemoryError("CUDA out of memory")
    emptied = []
    monkeypatch.setattr(replay, "_auto_unsupported_reason", lambda model: None)
    monkeypatch.setattr(replay, "_unsupported_reason", lambda model: None)
    monkeypatch.setattr(replay, "GraphReplayBackend", exhausted)
    monkeypatch.setattr(replay.torch.cuda, "empty_cache", lambda: emptied.append(True))
    model = SimpleNamespace()
    assert prepare_replay_backend(model, "auto") == {
        "requested": "auto", "active": "scalar", "setup_seconds": 0.0,
        "reason": "CUDA memory exhausted while preparing graph recovery"}
    assert emptied and not hasattr(model, "_onyx_replay_backend")
    # An explicit request still fails rather than silently changing speed.
    with pytest.raises(torch.OutOfMemoryError):
        prepare_replay_backend(model, "graph")


def test_concurrent_setup_and_close_are_idempotent(monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import onyx_cuda.replay_backend as replay
    calls = []
    class Backend:
        def __init__(self, model):
            calls.append("build")
            time.sleep(0.01)
            self.closed = False
            self.setup_seconds = 1
        def close(self):
            calls.append("close")
            time.sleep(0.01)
            self.closed = True
    monkeypatch.setattr(replay, "_unsupported_reason", lambda model: None)
    monkeypatch.setattr(replay, "GraphReplayBackend", Backend)
    model = SimpleNamespace()
    barrier = Barrier(4)
    def prepare(_):
        barrier.wait()
        return prepare_replay_backend(model)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(r["active"] == "graph" for r in pool.map(prepare, range(4)))
        list(pool.map(lambda _: close_replay_backend(model), range(4)))
    assert calls == ["build", "close"]


@pytest.mark.parametrize("width", [2, 3, 8])
def test_memory_failure_discards_partial_cache_and_keeps_graphs(monkeypatch, width):
    from contextlib import nullcontext
    from threading import RLock
    from onyx_cuda.replay_backend import GraphReplayBackend
    class Event:
        def record(self, stream): pass
        def synchronize(self): pass
    stream = SimpleNamespace(wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    released = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(True))
    class Cache(HistoryCache):
        def extend(self, model, ids):
            self.past_key_values.tokens.extend(ids[0].tolist())
            raise torch.OutOfMemoryError("injected allocation failure")
    backend = GraphReplayBackend.__new__(GraphReplayBackend)
    backend._lock = RLock(); backend.device = "cpu"; backend._event = None
    backend.closed = False
    backend._stage_bundles = {"allocated": object()}
    backend.supports = lambda cache, ids: not backend.closed
    cache = Cache()
    assert backend.extend(cache, torch.full((1, width), 5)) is None
    assert cache.past_key_values.tokens == [8]
    # Only this recovery falls back; later requests keep the graphs.
    assert not backend.closed and backend._stage_bundles and released == [True]


@pytest.mark.gpu
def test_graph_recovery_exact_concurrent_streams_and_cleanup(monkeypatch, gpu_model_selection):
    from concurrent.futures import ThreadPoolExecutor
    from transformers.models.qwen2 import modeling_qwen2 as qwen2
    from transformers.models.qwen3 import modeling_qwen3 as qwen3
    from onyx_cuda.model import load_model_pair
    from onyx_cuda.cache import CacheState, snapshot_cache
    from onyx_cuda.prefill import prefill
    from onyx_cuda.prompt import format_prompt
    from onyx_cuda.speculative import generate_speculative, generate_speculative_events
    from onyx_cuda.benchmark_corpus import CORPUS

    pair = load_model_pair(selection=gpu_model_selection)
    original_forward = pair.target.model.forward
    qwen2_attention = qwen2.ALL_ATTENTION_FUNCTIONS["sdpa"]
    qwen3_attention = qwen3.ALL_ATTENTION_FUNCTIONS["sdpa"]
    configuration = prepare_replay_backend(pair.target.model)
    if configuration["active"] != "graph":
        pytest.skip(configuration["reason"])
    backend = pair.target.model._onyx_replay_backend
    assert prepare_replay_backend(pair.target.model)["setup_seconds"] == configuration["setup_seconds"]
    try:
        if backend.strategy == "bmm":
            assert set(backend.widths) == set(backend._bmm_widths)
            assert all(bundle["use_bmm"] for bundle in backend._stage_bundles.values())
        else:
            assert backend.widths == (2, 3, 8, 16)
            assert not backend._bmm_widths
            assert all(not bundle["use_bmm"] for bundle in backend._stage_bundles.values())
        ids = format_prompt(pair.target.tokenizer, [{"role": "user", "content": "Explain caching."}],
                            enable_thinking=False).token_ids
        max_w = max(backend.widths)
        with torch.inference_mode():
            initial = prefill(pair.target.model, ids)
            seed = CacheState.from_prefill(initial.past_key_values, initial.logits.device)
            scalar = snapshot_cache(seed)
            token = initial.token_id.item()
            inputs, rows, references = [], [], {}
            for i in range(max_w):
                inputs.append(token)
                row = scalar.extend(pair.target.model, torch.tensor([[token]], device="cuda"))
                rows.append(row)
                token = row[:, -1].argmax(-1).item()
                if i + 1 in backend.widths:
                    references[i + 1] = (snapshot_cache(scalar), torch.cat(rows, 1))

        def run(width):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream), torch.inference_mode():
                cache = snapshot_cache(seed)
                actual = backend.extend(cache, torch.tensor([inputs[:width]], device="cuda"))
                stream.synchronize()
                reference, expected = references[width]
                return (torch.equal(actual, expected) and
                        torch.equal(cache.attention_mask, reference.attention_mask) and
                        torch.equal(cache.cache_position, reference.cache_position) and
                        all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                            for a, b in zip(cache.past_key_values.layers, reference.past_key_values.layers)))

        torch.cuda.synchronize()
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert all(executor.map(run, (max_w, 2, 3, 8)))
        # A later graph replay must not overwrite a previous caller's logits.
        with torch.inference_mode():
            actual = backend.extend(snapshot_cache(seed), torch.tensor([inputs[:8]], device="cuda"))
            saved = actual.clone()
            backend.extend(snapshot_cache(seed), torch.tensor([[inputs[0]] * 8], device="cuda"))
            assert torch.equal(actual, saved)
        del initial, seed, scalar, references, row, rows, actual, saved
        for name in ("cache_long", "apology"):
            case = next(c for c in CORPUS if c["name"] == name)
            ids = format_prompt(pair.target.tokenizer, case["messages"], enable_thinking=False).token_ids
            args = dict(draft_model=pair.draft.model, target_model=pair.target.model,
                        prompt_token_ids=ids, max_tokens=512,
                        eos_token_ids=pair.target.tokenizer.eos_token_id)
            oracle = generate_speculative(**args, gamma=0)
            result = generate_speculative(**args, gamma=2, measure=True)
            assert (result.token_ids, result.finish_reason) == (oracle.token_ids, oracle.finish_reason)
            assert result.timings.replay_stats["chunked_history_tokens"] > 0
            assert result.timings.replay_stats["graph_replay_fallbacks"] == 0
            events = generate_speculative_events(**args, gamma=2)
            for _ in range(min(190, len(oracle.token_ids))):
                next(events)
            events.close()
            del events, result, oracle
        assert pair.target.model.forward == original_forward
        assert qwen2.ALL_ATTENTION_FUNCTIONS["sdpa"] is qwen2_attention
        assert qwen3.ALL_ATTENTION_FUNCTIONS["sdpa"] is qwen3_attention
        from onyx_cuda.replay_backend import GraphReplayBackend
        original_call = GraphReplayBackend.__call__
        def exhaust_after_forward(self, **kwargs):
            original_call(self, **kwargs)
            raise torch.OutOfMemoryError("injected post-forward memory pressure")
        initial = prefill(pair.target.model, ids)
        cache = CacheState.from_prefill(initial.past_key_values, initial.logits.device)
        length = cache.length
        with monkeypatch.context() as patch:
            patch.setattr(GraphReplayBackend, "__call__", exhaust_after_forward)
            assert backend.extend(cache, initial.token_id.reshape(1, 1).expand(1, 8)) is None
        assert cache.length == length
        assert all(layer.keys.shape[-2] == length for layer in cache.past_key_values.layers)
        assert not backend.closed and backend._stage_bundles
        # The retained graphs still serve the next recovery.
        assert backend.extend(cache, initial.token_id.reshape(1, 1).expand(1, 8)) is not None
        assert cache.length == length + 8
        del cache, initial
    finally:
        close_replay_backend(pair.target.model)
    assert backend.closed and not backend._stage_bundles
    close_replay_backend(pair.target.model)
    from onyx_cuda.replay_backend import GraphReplayBackend
    original_stage = GraphReplayBackend._build_stage_width
    attempts = []
    def fail_during_stage_setup(self, model, width):
        if width == 8:
            raise RuntimeError("injected graph setup failure")
        attempts.append(True)
        return original_stage(self, model, width)
    with monkeypatch.context() as patch:
        patch.setattr(GraphReplayBackend, "_build_stage_width", fail_during_stage_setup)
        with pytest.raises(RuntimeError, match="injected graph setup failure"):
            prepare_replay_backend(pair.target.model)
    assert not hasattr(pair.target.model, "_onyx_replay_backend")


@pytest.mark.gpu
@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-0.6B"])
def test_graph_recovery_self_qualifies_bitwise_on_qwen2_and_qwen3(model_id, monkeypatch, record_model_revision):
    from concurrent.futures import ThreadPoolExecutor
    from onyx_cuda.cache import CacheState, snapshot_cache
    from onyx_cuda.model import load_model
    from onyx_cuda.prefill import prefill
    from onyx_cuda.prompt import format_prompt
    from onyx_cuda.revisions import MODEL_REVISIONS
    from onyx_cuda.replay_backend import GraphReplayBackend

    loaded = load_model(model_id, revision=MODEL_REVISIONS[model_id])
    record_model_revision(model_id, loaded)
    model = loaded.model
    configuration = prepare_replay_backend(model, "auto")
    assert configuration["active"] == "graph", configuration
    assert configuration["strategy"] in ("bmm", "stage")
    backend = model._onyx_replay_backend
    try:
        if backend.strategy == "bmm":
            assert set(backend.widths) == set(backend._bmm_widths)
            assert all(bundle["use_bmm"] for bundle in backend._stage_bundles.values())
        else:
            assert backend.widths == (2, 3, 8, 16)
            assert not backend._bmm_widths
            assert all(not bundle["use_bmm"] for bundle in backend._stage_bundles.values())
        ids = format_prompt(loaded.tokenizer, [{"role": "user", "content": "Explain caching."}],
                            enable_thinking=False).token_ids
        max_w = max(backend.widths)
        with torch.inference_mode():
            initial = prefill(model, ids)
            seed = CacheState.from_prefill(initial.past_key_values, initial.logits.device)
            scalar = snapshot_cache(seed)
            token = initial.token_id.item()
            inputs, rows, references = [], [], {}
            for i in range(max_w):
                inputs.append(token)
                row = scalar.extend(model, torch.tensor([[token]], device="cuda"))
                rows.append(row)
                token = row[:, -1].argmax(-1).item()
                if i + 1 in backend.widths:
                    references[i + 1] = (snapshot_cache(scalar), torch.cat(rows, 1))

        def run(width):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream), torch.inference_mode():
                cache = snapshot_cache(seed)
                actual = backend.extend(cache, torch.tensor([inputs[:width]], device="cuda"))
                stream.synchronize()
                reference, expected = references[width]
                return (torch.equal(actual, expected)
                        and torch.equal(cache.attention_mask, reference.attention_mask)
                        and torch.equal(cache.cache_position, reference.cache_position)
                        and all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                                for a, b in zip(cache.past_key_values.layers, reference.past_key_values.layers)))

        torch.cuda.synchronize()
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert all(executor.map(run, (max_w, 2, 3, 8)))

        # Verify expected_tokens fast-head path preserves exact KV cache, exact argmax,
        # and exact final logits when exact_last=True.
        with torch.inference_mode():
            cache = snapshot_cache(seed)
            reference, expected = references[max_w]
            expected_ids = expected.argmax(-1)[0].tolist()
            actual = backend.extend(cache, torch.tensor([inputs[:max_w]], device="cuda"),
                                    expected_tokens=expected_ids, exact_last=True)
            assert actual is not None
            assert actual.argmax(-1)[0].tolist() == expected_ids
            assert torch.equal(actual[:, -1, :], expected[:, -1, :])
            assert all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                       for a, b in zip(cache.past_key_values.layers, reference.past_key_values.layers))
            # A corrupted expected token triggers exact recomputation and preserves exact mismatch detection.
            bad_expected = list(expected_ids)
            bad_expected[0] = (bad_expected[0] + 1) % expected.shape[-1]
            cache2 = snapshot_cache(seed)
            actual2 = backend.extend(cache2, torch.tensor([inputs[:max_w]], device="cuda"),
                                     expected_tokens=bad_expected, exact_last=False)
            assert torch.equal(actual2[:, 0, :], expected[:, 0, :])
            assert actual2.argmax(-1)[0].tolist() == expected_ids

            # Verify extend_verified (unconstrained and constrained with TokenMasks)
            # commits on exact match, rejects on mismatch without mutating cache.
            from onyx_cuda.masking import TokenMask

            cache3 = snapshot_cache(seed)
            matched, last_logits = backend.extend_verified(
                cache3, torch.tensor([inputs[:max_w]], device="cuda"),
                expected_tokens=expected_ids, exact_last=True, mask_verified=True,
            )
            assert matched and torch.equal(last_logits, expected[:, -1, :])
            assert all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                       for a, b in zip(cache3.past_key_values.layers, reference.past_key_values.layers))

            cache_bad = snapshot_cache(seed)
            matched_bad, last_bad = backend.extend_verified(
                cache_bad, torch.tensor([inputs[:max_w]], device="cuda"),
                expected_tokens=bad_expected, exact_last=False, mask_verified=True,
            )
            assert not matched_bad and last_bad is None and cache_bad.length == seed.length

            masks = []
            for pos, tok in enumerate(expected_ids):
                blocked = torch.ones(expected.shape[-1], dtype=torch.bool, device="cuda")
                other = (tok + 1) % expected.shape[-1]
                blocked[tok] = False
                if pos % 2 == 0:
                    blocked[other] = False
                    masks.append(TokenMask(blocked, 2))
                else:
                    masks.append(TokenMask(blocked, 1))
            cache4 = snapshot_cache(seed)
            matched_c, last_c = backend.extend_verified(
                cache4, torch.tensor([inputs[:max_w]], device="cuda"),
                expected_tokens=expected_ids, exact_last=True,
                expected_choices=masks, mask_verified=True,
            )
            assert matched_c and torch.equal(last_c, expected[:, -1, :])
            assert all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                       for a, b in zip(cache4.past_key_values.layers, reference.past_key_values.layers))
            del cache3, cache4, cache_bad, last_logits, last_c, masks

        # OOM mid-replay leaves caller cache untouched and keeps graphs reusable.
        original_call = GraphReplayBackend.__call__
        def exhaust(self, **kwargs):
            original_call(self, **kwargs)
            raise torch.OutOfMemoryError("injected OOM")
        cache = snapshot_cache(seed)
        length = cache.length
        with monkeypatch.context() as patch:
            patch.setattr(GraphReplayBackend, "__call__", exhaust)
            assert backend.extend(cache, torch.tensor([inputs[:8]], device="cuda")) is None
        assert cache.length == length and not backend.closed
        assert backend.extend(cache, torch.tensor([inputs[:8]], device="cuda")) is not None
        assert cache.length == length + 8
        del initial, seed, scalar, references, row, rows, cache, cache2, actual, actual2
    finally:
        close_replay_backend(model)
    assert backend.closed and not hasattr(model, "_onyx_replay_backend")
    # Also verify off mode cleanly disables recovery without leaking tensors.
    assert prepare_replay_backend(model, "off")["active"] == "off"
    assert getattr(model, "_onyx_replay_disabled", False) is True
    close_replay_backend(model)
    assert not hasattr(model, "_onyx_replay_disabled")


def test_hybrid_norm_and_adaptive_tiled_linear_match_scalar():
    import onyx_cuda.replay_backend as rb

    class FakeRMSNorm(torch.nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, dim, dtype=torch.float16))
            self.variance_epsilon = eps

        def forward(self, hidden_states):
            input_dtype = hidden_states.dtype
            hidden_states = hidden_states.to(torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
            return self.weight * hidden_states.to(input_dtype)

    gen = torch.Generator().manual_seed(7)
    x = torch.randn((1, 4, 64), generator=gen, dtype=torch.float16)
    norm = FakeRMSNorm(64)
    assert torch.equal(rb._hybrid_norm(norm, x), rb._norm_per_token(norm, x))
    # Fallback path when module lacks variance_epsilon/weight attributes.
    custom = lambda t: t * 2
    assert torch.equal(rb._hybrid_norm(custom, x), rb._norm_per_token(custom, x))

    # Adaptive _tiled_linear matches scalar F.linear on both narrow and wide in_features.
    for in_f, out_f in ((32, 300), (4100, 150)):
        inp = torch.randn((3, in_f), generator=gen, dtype=torch.float32)
        w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32)
        b = torch.randn((out_f,), generator=gen, dtype=torch.float32)
        out = torch.empty((3, out_f), dtype=torch.float32)
        rb._tiled_linear(inp, w, out, b)
        ref = torch.nn.functional.linear(inp, w, b)
        assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
