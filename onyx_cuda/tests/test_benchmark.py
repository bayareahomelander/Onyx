"""Paired summaries report every mode and the cases slower than target-only."""

import json
from types import SimpleNamespace

import pytest

from onyx_cuda.benchmark import select_modes, summarize
from onyx_cuda.config import DEFAULT_GAMMA


def row(name, baseline, fixed, graph=None):
    medians = {"gamma0": baseline, "gamma2": fixed}
    if graph is not None:
        medians["gamma2_graph"] = graph
    return {"name": name, "median_seconds": medians}


def test_summary_keeps_regressions_visible_beside_the_aggregate():
    report = summarize([row("winner", 10, 5), row("loser", 0.1, 0.2)])
    assert report["speedup_vs_target"]["gamma2"] == pytest.approx(10.1 / 5.2)
    assert report["slower_than_target"] == {"gamma2": ["loser"]}


def test_graph_modes_run_only_when_graphs_are_active():
    assert select_modes({"active": "graph"}, (2,)) == {"gamma0": (0, False), "gamma2": (2, False),
                                                       "gamma2_graph": (2, True)}
    assert list(select_modes({"active": "scalar", "reason": "unsupported"}, (2,))) == ["gamma0", "gamma2"]
    # Without --gamma the comparison covers the service default.
    assert list(select_modes({"active": "scalar"})) == ["gamma0", f"gamma{DEFAULT_GAMMA}"]
    assert list(select_modes({"active": "graph"}, (2, 3))) == [
        "gamma0", "gamma2", "gamma2_graph", "gamma3", "gamma3_graph"]


def test_graph_summary_reports_every_mode_and_graph_saving():
    report = summarize([row("winner", 10, 5, 4.5)])
    assert set(report["speedup_vs_target"]) == {"gamma0", "gamma2", "gamma2_graph"}
    assert report["graph_latency_reduction_vs_scalar"] == {"gamma2": pytest.approx(0.1)}
    assert "graph_latency_reduction_vs_scalar" not in summarize([row("winner", 10, 5)])
    extra = row("winner", 10, 5, 4.5)
    extra["median_seconds"].update(gamma3=4, gamma3_graph=3)
    report = summarize([extra])
    assert list(report["speedup_vs_target"]) == ["gamma0", "gamma2", "gamma2_graph", "gamma3", "gamma3_graph"]
    assert report["graph_latency_reduction_vs_scalar"] == {"gamma2": pytest.approx(0.1),
                                                           "gamma3": pytest.approx(0.25)}


@pytest.fixture
def benchmark(monkeypatch):
    import torch
    import onyx_cuda.benchmark as module
    from onyx_cuda.benchmark_corpus import CORPUS
    from onyx_cuda.generation import (AcceptedTokenEvent, GenerationFinishedEvent, GenerationResult,
                                      SpeculationStats)

    model = SimpleNamespace(config=SimpleNamespace(vocab_size=8))
    tokenizer = SimpleNamespace(eos_token_id=7)
    graphs = SimpleNamespace(closed=False)
    state = SimpleNamespace(graph=True, calls=[], closes=0, close_during_run=False, fallback_during_run=False,
                            replay_mode="graph")

    def prepare(target, mode):
        assert target is model and mode == state.replay_mode
        if mode == "scalar":
            return {"requested": "scalar", "active": "scalar", "setup_seconds": 0.0}
        if not state.graph:
            return {"requested": "graph", "active": "scalar", "reason": "unsupported", "setup_seconds": 0.0}
        target._onyx_replay_backend = graphs
        return {"requested": "graph", "active": "graph", "setup_seconds": 1.5}

    def close(target):
        state.closes += 1
        if hasattr(target, "_onyx_replay_backend"):
            del target._onyx_replay_backend

    def generate(*, gamma, measure, **_):
        attached = getattr(model, "_onyx_replay_backend", None)
        state.calls.append((gamma, attached is graphs))
        if attached is not None and state.close_during_run:
            graphs.closed = True
        # Target-only generation has no speculative counters.
        speculation = SpeculationStats(2, 1, 1, {"graph_replay_fallbacks": int(
            attached is not None and state.fallback_during_run)}) if gamma else None
        yield AcceptedTokenEvent(1)
        yield GenerationFinishedEvent(GenerationResult([1], None, "eos", speculation=speculation))

    pair = SimpleNamespace(target=SimpleNamespace(model=model, tokenizer=tokenizer, model_id="t", revision="r"),
                           draft=SimpleNamespace(model=object(), model_id="d", revision="r"))
    monkeypatch.setattr(module, "CORPUS", [CORPUS[0], next(c for c in CORPUS if c["regex"])])
    monkeypatch.setattr(module, "load_model_pair", lambda **_: pair)
    monkeypatch.setattr(module, "prepare_replay_backend", prepare)
    monkeypatch.setattr(module, "close_replay_backend", close)
    monkeypatch.setattr(module, "generate_speculative_events", generate)
    monkeypatch.setattr(module, "format_prompt", lambda *_, **__: SimpleNamespace(token_ids=[1, 2]))
    monkeypatch.setattr(module, "get_token_byte_vocabulary", lambda *_: object())
    for name, value in (("synchronize", None), ("reset_peak_memory_stats", None),
                        ("max_memory_allocated", 0), ("memory_allocated", 0), ("get_device_name", "fake")):
        monkeypatch.setattr(torch.cuda, name, lambda *_, value=value: value)
    state.model, state.graphs, state.run = model, graphs, module.run
    return state


@pytest.mark.parametrize("graph", [True, False])
def test_one_run_interleaves_every_mode_and_attaches_graphs_only_to_graph_modes(benchmark, tmp_path, graph):
    benchmark.graph = graph
    report = benchmark.run(tmp_path / "report.json", repetitions=2)
    modes = [(0, False), (DEFAULT_GAMMA, False)]
    if graph:
        modes += [(DEFAULT_GAMMA, True)]
    assert set(benchmark.calls) == set(modes)
    assert len(benchmark.calls) == 2 * len(modes) * 3  # Two cases; one warmup and two measured runs.
    assert list(report["settings"]["modes"]) == list(report["cases"][0]["median_seconds"])
    assert report["settings"]["replay_backend"]["active"] == ("graph" if graph else "scalar")
    assert report["settings"]["draft_backend"]["requested"] == "graph"
    assert report["complete"] and report["correctness_passed"]
    assert benchmark.closes == 1 and not hasattr(benchmark.model, "_onyx_replay_backend")
    runs = report["cases"][0]["runs"]
    assert runs["gamma0"][0]["speculation"] is None
    assert runs[f"gamma{DEFAULT_GAMMA}"][0]["speculation"]["accepted_proposal_count"] == 1


def test_extra_gammas_join_the_same_interleaved_run(benchmark, tmp_path):
    report = benchmark.run(tmp_path / "report.json", repetitions=1, gammas=(2, 3))
    assert set(benchmark.calls) == {(0, False), (2, False), (2, True), (3, False), (3, True)}
    assert report["settings"]["modes"]["gamma3_graph"] == {"gamma": 3, "graph_recovery": True}
    assert list(report["summary"]["speedup_vs_target"]) == list(report["settings"]["modes"])


@pytest.mark.parametrize("gammas", [(), (2, 2), (0,), (True,)])
def test_invalid_gammas_fail_before_loading_models(benchmark, tmp_path, monkeypatch, gammas):
    import onyx_cuda.benchmark as module
    monkeypatch.setattr(module, "load_model_pair", lambda **_: pytest.fail("models must not load"))
    with pytest.raises(ValueError, match="gammas"):
        benchmark.run(tmp_path / "report.json", gammas=gammas)


def test_per_request_graph_fallback_fails_without_measurement(benchmark, tmp_path):
    benchmark.fallback_during_run = True
    output = tmp_path / "report.json"
    with pytest.raises(RuntimeError, match="Graph recovery fell back"):
        benchmark.run(output, repetitions=1)
    assert not json.loads(output.read_text())["complete"]
    # Graphs stay open after a per-request fallback; only the counters reveal it.
    assert not benchmark.graphs.closed


def test_graph_shutdown_during_the_run_fails_instead_of_timing_scalar_recovery(benchmark, tmp_path):
    benchmark.close_during_run = True
    output = tmp_path / "report.json"
    with pytest.raises(RuntimeError, match="Graph recovery closed"):
        benchmark.run(output, repetitions=1)
    saved = json.loads(output.read_text())
    assert not saved["complete"] and "Graph recovery closed" in saved["error"]
    assert benchmark.closes == 1


def test_include_no_recovery_times_off_mode_and_reports_parity(benchmark, tmp_path, monkeypatch):
    import onyx_cuda.benchmark as module
    from onyx_cuda.generation import (AcceptedTokenEvent, GenerationFinishedEvent, GenerationResult,
                                      SpeculationStats)

    seen = []
    def generate(*, gamma, measure, **kwargs):
        off = getattr(benchmark.model, "_onyx_replay_disabled", False)
        seen.append((gamma, off, getattr(benchmark.model, "_onyx_replay_backend", None) is benchmark.graphs))
        # Simulate a 1-ULP tie divergence on the regex case only when recovery is off.
        token = 2 if (off and kwargs.get("regex")) else 1
        speculation = SpeculationStats(2, 1, 1, {"graph_replay_fallbacks": 0}) if gamma else None
        yield AcceptedTokenEvent(token)
        yield GenerationFinishedEvent(GenerationResult([token], None, "eos", speculation=speculation))

    monkeypatch.setattr(module, "generate_speculative_events", generate)
    report = benchmark.run(tmp_path / "report_off.json", repetitions=1, include_no_recovery=True)
    off_mode = f"gamma{DEFAULT_GAMMA}_off"
    assert off_mode in report["settings"]["modes"]
    assert report["complete"] and report["correctness_passed"]
    assert report["summary"]["no_recovery_parity"][off_mode]["matched"] == 1
    assert report["summary"]["no_recovery_parity"][off_mode]["total"] == 2
    assert len(report["summary"]["no_recovery_parity"][off_mode]["diverged"]) == 1
    assert any(off and not has_graph for _, off, has_graph in seen)
    assert not hasattr(benchmark.model, "_onyx_replay_disabled")


def test_sampled_run_seeds_each_case_and_reports_parity_without_recovery(benchmark, tmp_path, monkeypatch):
    import onyx_cuda.benchmark as module
    from onyx_cuda.generation import (AcceptedTokenEvent, GenerationFinishedEvent, GenerationResult,
                                      SpeculationStats)

    seen = set()

    def generate(*, gamma, temperature, top_p, seed, **kwargs):
        seen.add((gamma, temperature, top_p, seed))
        token = 2 if gamma and kwargs.get("regex") else 1  # Rounding changed one sample.
        speculation = SpeculationStats(2, 1, 1, {"graph_replay_fallbacks": 0}) if gamma else None
        yield AcceptedTokenEvent(token)
        yield GenerationFinishedEvent(GenerationResult([token], None, "length", speculation=speculation))

    monkeypatch.setattr(module, "generate_speculative_events", generate)
    benchmark.replay_mode = "scalar"  # Sampling never uses recovery graphs.
    report = benchmark.run(tmp_path / "sampled.json", repetitions=1, temperature=0.7, top_p=0.8)
    mode = f"gamma{DEFAULT_GAMMA}"
    assert seen == {(gamma, 0.7, 0.8, seed) for gamma in (0, DEFAULT_GAMMA) for seed in (0, 1)}
    assert list(report["settings"]["modes"]) == ["gamma0", mode]
    assert (report["settings"]["temperature"], report["settings"]["top_p"]) == (0.7, 0.8)
    assert report["complete"]
    parity = report["summary"]["no_recovery_parity"]
    assert list(parity) == [mode]
    assert (parity[mode]["matched"], parity[mode]["total"], len(parity[mode]["diverged"])) == (1, 2, 1)
    with pytest.raises(ValueError, match="numerical recovery"):
        benchmark.run(tmp_path / "off.json", temperature=0.7, include_no_recovery=True)
