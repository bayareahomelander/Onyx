"""Startup selection, snapshot identity, and model compatibility boundaries."""

from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

import onyx_cuda.model as model
import onyx_cuda.server as server
from onyx_cuda.config import DEFAULT_DRAFT_MODEL, DEFAULT_TARGET_MODEL, resolve_model_selection
from onyx_cuda.revisions import MODEL_REVISIONS


def test_selection_preserves_defaults_and_explicit_fields_override_environment(monkeypatch):
    defaults = resolve_model_selection()
    assert defaults.target_model == DEFAULT_TARGET_MODEL
    assert defaults.draft_model == DEFAULT_DRAFT_MODEL
    assert defaults.target_revision == MODEL_REVISIONS[DEFAULT_TARGET_MODEL]
    assert defaults.draft_revision == MODEL_REVISIONS[DEFAULT_DRAFT_MODEL]
    monkeypatch.setenv("ONYX_TARGET_MODEL", "example/environment")
    monkeypatch.setenv("ONYX_TARGET_REVISION", "environment-branch")
    monkeypatch.setenv("ONYX_DRAFT_MODEL", "example/draft")
    chosen = resolve_model_selection(target_model="example/explicit", target_revision="release")
    assert (chosen.target_model, chosen.target_revision) == ("example/explicit", "release")
    assert (chosen.draft_model, chosen.draft_revision) == ("example/draft", None)
    assert resolve_model_selection().target_revision == "environment-branch"


@pytest.mark.parametrize("name,value", [
    ("ONYX_TARGET_MODEL", ""), ("ONYX_TARGET_MODEL", "../weights"),
    ("ONYX_DRAFT_MODEL", "https://example.com/model"), ("ONYX_TARGET_REVISION", " "),
    ("ONYX_DRAFT_REVISION", "main "), ("ONYX_TARGET_MODEL", "owner/repo/extra"),
])
def test_invalid_selection_fails_at_app_creation(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        server.create_app()


def test_local_directory_is_not_interpreted_as_a_remote_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "weights").mkdir()
    with pytest.raises(ValueError, match="repository IDs"):
        resolve_model_selection(target_model="weights")


@pytest.mark.parametrize("gamma", [0, 2])
def test_startup_selection_is_frozen_and_metadata_is_observed(monkeypatch, gamma):
    calls = []
    monkeypatch.setenv("ONYX_TARGET_MODEL", "example/target")
    monkeypatch.setenv("ONYX_DRAFT_MODEL", "example/draft")

    def load(name, *, revision, **_kw):
        calls.append((name, revision))
        return model.LoadedModel(SimpleNamespace(dtype=torch.float16, _onyx_model_id=name), object(), "a" * 40)

    monkeypatch.setattr(model, "_preflight_pair_vram", lambda *a, **k: None)
    monkeypatch.setattr(model, "load_model", load)
    monkeypatch.setattr(model, "_require_compatible_models", lambda *_: None)
    app = server.create_app(gamma=gamma, target_revision="release")
    monkeypatch.setenv("ONYX_TARGET_MODEL", "example/changed-after-creation")
    assert calls == []
    with TestClient(app) as client:
        health = client.get("/").json()
        configuration = client.get("/v1/models").json()["data"][0]["configuration"]
        assert health["models"] == configuration
        assert configuration["target"] == {
            "id": "example/target", "revision": "a" * 40,
            "precision": "torch.float16", "validated_snapshot": False,
        }
        assert (configuration["draft"] is not None) == (gamma > 0)
    assert calls == [("example/target", "release")] + ([("example/draft", None)] if gamma else [])


def test_model_options_are_not_silently_ignored_with_injected_engines():
    with pytest.raises(ValueError, match="injected engine"):
        server.create_app(engine=object(), target_model="example/target")
    with pytest.raises(ValueError, match="injected engine"):
        server.create_app(load_engine=lambda: object(), draft_revision="release")


@pytest.mark.parametrize("requested", [None, "branch", "b" * 40])
def test_custom_revision_resolves_once_and_pins_tokenizer_and_weights(monkeypatch, requested):
    observed = []
    resolved = "b" * 40
    config = SimpleNamespace(_commit_hash=resolved)
    monkeypatch.setattr(model, "require_cuda", lambda: "cuda:0")
    monkeypatch.setattr(model.AutoConfig, "from_pretrained", lambda name, **kw:
                        observed.append(("config", name, kw["revision"])) or config)
    monkeypatch.setattr(model.AutoTokenizer, "from_pretrained", lambda name, **kw:
                        observed.append(("tokenizer", name, kw["revision"])) or object())
    class Weights:
        def to(self, device):
            pytest.fail("Model must load directly on CUDA, not be moved after CPU loading")
        def eval(self):
            return self
    def weights(name, **kw):
        assert kw["dtype"] == torch.float16
        assert kw["device_map"] == {"": "cuda:0"}
        observed.append(("weights", name, kw["revision"]))
        return Weights()
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", weights)
    monkeypatch.setattr(model, "_validate_tokenizer", lambda *_: None)
    monkeypatch.setattr(model, "_check_vram_fit", lambda *a, **k: None)
    monkeypatch.setattr(model, "_validate_runtime", lambda *_: None)
    loaded = model.load_model("example/custom", revision=requested)
    assert loaded.model_id == "example/custom"
    assert len(loaded) == 3  # Preserve the existing unpacking contract.
    assert loaded.revision == resolved
    assert observed == [("config", "example/custom", requested),
                        ("tokenizer", "example/custom", resolved), ("weights", "example/custom", resolved)]


@pytest.mark.parametrize("bad_config,message", [
    (SimpleNamespace(_commit_hash=None), "resolve a revision"),
    (SimpleNamespace(_commit_hash="c" * 40), "differs from the validation pin"),
    (SimpleNamespace(_commit_hash="b" * 40, quantization_config={}), "Prequantized"),
])
def test_resolution_and_quantization_errors_prevent_weight_loading(monkeypatch, bad_config, message):
    monkeypatch.setattr(model, "require_cuda", lambda: "cuda:0")
    monkeypatch.setattr(model.AutoConfig, "from_pretrained", lambda *a, **kw: bad_config)
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: pytest.fail("Loaded weights"))
    with pytest.raises((ValueError, RuntimeError), match=message):
        model.load_model("example/custom", revision="b" * 40)


def test_unsupported_target_tokenizer_fails_before_weights(monkeypatch):
    monkeypatch.setattr(model, "require_cuda", lambda: "cuda:0")
    monkeypatch.setattr(model.AutoConfig, "from_pretrained", lambda *a, **kw:
                        SimpleNamespace(_commit_hash="b" * 40, vocab_size=2))
    class UnsupportedTokenizer:
        all_special_ids = []
        def get_vocab(self):
            return {"a": 0}
    tokenizer = UnsupportedTokenizer()
    monkeypatch.setattr(model.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: pytest.fail("Loaded weights"))
    with pytest.raises(ValueError, match="ByteLevel"):
        model.load_model("example/custom")


@pytest.mark.parametrize("broken", [False, True])
def test_runtime_probe_exercises_cache_replay(broken):
    from transformers.cache_utils import DynamicCache

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(vocab_size=4)
            self.calls = 0
        def forward(self, input_ids, past_key_values=None, **kwargs):
            self.calls += 1
            cache = past_key_values if past_key_values is not None else DynamicCache()
            values = torch.zeros((1, 1, input_ids.shape[1], 2))
            cache.update(values, values, 0)
            logits = torch.zeros((1, input_ids.shape[1], 4))
            if broken and self.calls == 3:
                logits += 1
            return SimpleNamespace(logits=logits, past_key_values=cache)
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, tokenize, **kw: [1, 2, 3] if tokenize else "Hi")
    toy = ToyModel()
    toy._onyx_model_id = "example/toy"
    loaded = model.LoadedModel(toy, tokenizer, "snapshot")
    if broken:
        with pytest.raises(RuntimeError, match="Cache replay changed"):
            model._validate_runtime(loaded)
    else:
        model._validate_runtime(loaded)
    assert toy.calls == 3


def test_failed_model_load_prevents_application_startup(monkeypatch):
    def fail(*a, **kw):
        raise RuntimeError("Selected model does not fit on CUDA")
    monkeypatch.setattr(model, "_preflight_pair_vram", lambda *a, **k: None)
    monkeypatch.setattr(model, "load_model", fail)
    with pytest.raises(RuntimeError, match="does not fit"):
        with TestClient(server.create_app(target_model="example/custom")):
            pytest.fail("Application became ready")


def test_vram_guard_setting_validation_and_startup_freezing(monkeypatch):
    from onyx_cuda.config import resolve_vram_guard

    assert resolve_vram_guard() == "on"
    assert resolve_vram_guard("off") == "off"
    monkeypatch.setenv("ONYX_VRAM_GUARD", "off")
    assert resolve_vram_guard() == "off"

    for bad in ("true", "1", "yes", "free", ""):
        monkeypatch.setenv("ONYX_VRAM_GUARD", bad)
        with pytest.raises(ValueError, match="ONYX_VRAM_GUARD must be on or off"):
            resolve_vram_guard()
        with pytest.raises(ValueError, match="ONYX_VRAM_GUARD must be on or off"):
            server.create_app(engine=object())

    # The app freezes ONYX_VRAM_GUARD at creation time.
    seen = []
    monkeypatch.setenv("ONYX_VRAM_GUARD", "off")
    monkeypatch.setattr(
        server, "_load_configured_engine",
        lambda gamma, selection, *, vram_guard=None: seen.append(vram_guard) or object(),
    )
    app = server.create_app()
    monkeypatch.setenv("ONYX_VRAM_GUARD", "on")
    with TestClient(app):
        pass
    assert seen == ["off"]


def test_vram_guard_fails_fast_before_loading_weights_and_supports_opt_out(monkeypatch):
    import onyx_cuda.preflight as preflight

    gib = 1024 ** 3
    config = SimpleNamespace(_commit_hash="a" * 40)
    monkeypatch.setattr(model, "require_cuda", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(model.AutoConfig, "from_pretrained", lambda *a, **k: config)
    monkeypatch.setattr(model.AutoTokenizer, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(model, "_validate_tokenizer", lambda *_: None)
    monkeypatch.setattr(model, "_validate_runtime", lambda *_: None)
    monkeypatch.setattr(preflight, "estimate_memory", lambda cfg, *a, **k: {"fp16_weight_bytes": int(15.26 * gib)})
    empty_calls = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (int(4.96 * gib), int(6.00 * gib)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: pytest.fail("Loaded weights"))

    with pytest.raises(RuntimeError) as exc:
        model.load_model("example/large")
    message = str(exc.value)
    assert "example/large" in message
    assert "15.26 GiB" in message
    assert "4.96 GiB free" in message
    assert "6.00 GiB total" in message
    assert "ONYX_TARGET_MODEL" in message
    assert "ONYX_DRAFT_MODEL" in message
    assert "ONYX_VRAM_GUARD=off" in message
    assert empty_calls == [1]

    # Opting out bypasses estimation and VRAM queries and proceeds to weight loading.
    loaded_weights = []
    class FakeWeights:
        def eval(self):
            return self
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained",
                        lambda name, **kw: loaded_weights.append(name) or FakeWeights())
    monkeypatch.setattr(preflight, "estimate_memory", lambda *a, **k: pytest.fail("Ran estimator when guard=off"))
    monkeypatch.setenv("ONYX_VRAM_GUARD", "off")
    loaded = model.load_model("example/large")
    assert loaded.model_id == "example/large"
    assert loaded_weights == ["example/large"]


def test_vram_guard_reclaims_cached_memory_before_rejecting(monkeypatch):
    import onyx_cuda.preflight as preflight

    gib = 1024 ** 3
    config = SimpleNamespace(_commit_hash="a" * 40)
    monkeypatch.setattr(model, "require_cuda", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(model.AutoConfig, "from_pretrained", lambda *a, **k: config)
    monkeypatch.setattr(model.AutoTokenizer, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(model, "_validate_tokenizer", lambda *_: None)
    monkeypatch.setattr(model, "_validate_runtime", lambda *_: None)
    monkeypatch.setattr(preflight, "estimate_memory", lambda cfg, *a, **k: {"fp16_weight_bytes": int(3.80 * gib)})
    readings = iter([(int(3.00 * gib), int(6.00 * gib)), (int(4.96 * gib), int(6.00 * gib))])
    reclaimed = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: next(readings))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: reclaimed.append(1))
    class FakeWeights:
        def eval(self):
            return self
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: FakeWeights())

    loaded = model.load_model("example/fits-after-reclaim")
    assert loaded.model_id == "example/fits-after-reclaim"
    assert reclaimed == [1]


def test_pair_vram_guard_checks_combined_weights_before_loading_target(monkeypatch):
    import onyx_cuda.preflight as preflight

    gib = 1024 ** 3
    sizes = {"example/target": int(4.00 * gib), "example/draft": int(1.50 * gib)}
    monkeypatch.setattr(model, "require_cuda", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(model.AutoConfig, "from_pretrained",
                        lambda name, **kw: SimpleNamespace(_commit_hash="a" * 40, _id=name))
    monkeypatch.setattr(preflight, "estimate_memory", lambda cfg, *a, **k: {"fp16_weight_bytes": sizes[cfg._id]})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (int(4.96 * gib), int(6.00 * gib)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(model, "load_model", lambda *a, **k: pytest.fail("Started loading target weights"))

    # Target alone (4.00 GiB) fits in 4.96 GiB free, but target + draft (5.50 GiB) does not.
    selection = resolve_model_selection(target_model="example/target", draft_model="example/draft")
    with pytest.raises(RuntimeError) as exc:
        model.load_model_pair(include_draft=True, selection=selection)
    message = str(exc.value)
    assert "example/target (4.00 GiB)" in message
    assert "example/draft (1.50 GiB)" in message
    assert "5.50 GiB" in message
    assert "4.96 GiB free" in message
    assert "6.00 GiB total" in message
    assert "ONYX_SPECULATIVE_GAMMA=0" in message

    # Target-only mode (include_draft=False) only checks the target and succeeds.
    loaded_targets = []
    monkeypatch.setattr(model, "load_model", lambda name, **kw: loaded_targets.append(name) or SimpleNamespace())
    pair = model.load_model_pair(include_draft=False, selection=selection)
    assert pair.draft is None and loaded_targets == ["example/target"]


def test_pytest_gpu_selection_options_and_8b_gate_collection(monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("onyx_test_conftest", Path(__file__).with_name("conftest.py"))
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)

    def make_config(**options):
        values = {
            "--require-cuda": False,
            "--target-model": None,
            "--target-revision": None,
            "--draft-model": None,
            "--draft-revision": None,
            **options,
        }
        return SimpleNamespace(getoption=lambda name: values[name])

    class FakeItem:
        def __init__(self, *markers):
            self._markers = set(markers)
            self.added = []

        def get_closest_marker(self, name):
            return object() if name in self._markers else None

        def add_marker(self, marker):
            self.added.append(marker)

    # Ambient environment variables never leak into pytest CLI model selection.
    monkeypatch.setenv("ONYX_TARGET_MODEL", "example/ambient")
    monkeypatch.setenv("ONYX_TARGET_REVISION", "ambient-branch")
    default_cfg = make_config()
    default_sel = conftest._gpu_selection_from_config(default_cfg)
    assert default_sel == resolve_model_selection(
        target_model=DEFAULT_TARGET_MODEL,
        target_revision=MODEL_REVISIONS[DEFAULT_TARGET_MODEL],
        draft_model=DEFAULT_DRAFT_MODEL,
        draft_revision=MODEL_REVISIONS[DEFAULT_DRAFT_MODEL],
    )
    assert conftest._is_default_gpu_selection(default_sel)

    override_cfg = make_config(**{"--target-model": "Qwen/Qwen2.5-1.5B-Instruct"})
    override_sel = conftest._gpu_selection_from_config(override_cfg)
    assert override_sel.target_model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert override_sel.target_revision == MODEL_REVISIONS["Qwen/Qwen2.5-1.5B-Instruct"]
    assert override_sel.draft_model == DEFAULT_DRAFT_MODEL
    assert override_sel.draft_revision == MODEL_REVISIONS[DEFAULT_DRAFT_MODEL]
    assert not conftest._is_default_gpu_selection(override_sel)

    unpinned_sel = conftest._gpu_selection_from_config(make_config(**{"--target-model": "example/custom"}))
    assert unpinned_sel.target_model == "example/custom" and unpinned_sel.target_revision is None

    with pytest.raises(pytest.UsageError, match="repository IDs"):
        conftest.pytest_configure(make_config(**{"--target-model": "../weights"}))
    with pytest.raises(pytest.UsageError, match="--target-revision"):
        conftest.pytest_configure(make_config(**{"--target-revision": " "}))

    monkeypatch.setattr(conftest.torch.cuda, "is_available", lambda: True)
    general_default, gate_default = FakeItem("gpu"), FakeItem("gpu", "gpu_8b")
    conftest.pytest_collection_modifyitems(default_cfg, [general_default, gate_default])
    assert not general_default.added and not gate_default.added

    general_override, gate_override = FakeItem("gpu"), FakeItem("gpu", "gpu_8b")
    conftest.pytest_collection_modifyitems(override_cfg, [general_override, gate_override])
    assert not general_override.added
    assert len(gate_override.added) == 1 and gate_override.added[0].name == "skip"


@pytest.mark.gpu
def test_real_vram_guard_rejects_default_8b_on_small_gpu_without_loading_weights(monkeypatch):
    free_bytes, total_bytes = torch.cuda.mem_get_info(torch.device("cuda:0"))
    if free_bytes >= 15 * 1024 ** 3:
        pytest.skip(f"GPU has {free_bytes / 1024 ** 3:.2f} GiB free; default 8B weights fit")
    monkeypatch.setattr(
        model.AutoModelForCausalLM, "from_pretrained",
        lambda *a, **k: pytest.fail("Oversized 8B weights must never be loaded"),
    )
    torch.cuda.reset_peak_memory_stats()

    with pytest.raises(RuntimeError) as pair_exc:
        model.load_model_pair()
    pair_msg = str(pair_exc.value)
    assert DEFAULT_TARGET_MODEL in pair_msg
    assert DEFAULT_DRAFT_MODEL in pair_msg
    assert "free" in pair_msg and "total" in pair_msg
    assert "ONYX_TARGET_MODEL" in pair_msg and "ONYX_DRAFT_MODEL" in pair_msg
    assert "ONYX_VRAM_GUARD=off" in pair_msg

    with pytest.raises(RuntimeError) as single_exc:
        model.load_model(DEFAULT_TARGET_MODEL)
    assert DEFAULT_TARGET_MODEL in str(single_exc.value)

    with pytest.raises(RuntimeError) as server_exc:
        with TestClient(server.create_app()):
            pytest.fail("Server started despite oversized default pair")
    assert DEFAULT_TARGET_MODEL in str(server_exc.value)
    assert torch.cuda.max_memory_allocated() == 0
    assert torch.cuda.memory_allocated() == 0


@pytest.mark.gpu
def test_real_nondefault_pair_selection_and_target_baseline(monkeypatch, record_model_revision):
    from onyx_cuda.speculative import generate_speculative

    # Reuse downloaded snapshots while genuinely changing the selected target.
    monkeypatch.setenv("ONYX_TARGET_MODEL", DEFAULT_DRAFT_MODEL)
    monkeypatch.setenv("ONYX_DRAFT_MODEL", DEFAULT_DRAFT_MODEL)
    with TestClient(server.create_app(gamma=2)) as client:
        pair = client.app.state.engines[server.MODEL_ID]
        record_model_revision(DEFAULT_DRAFT_MODEL, pair.target)
        assert pair.target.model_id == pair.draft.model_id == DEFAULT_DRAFT_MODEL
        payload = {"messages": [{"role": "user", "content": "Give four digits"}],
                   "regex": "[0-9]{4}", "max_tokens": 8}
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        arguments = server.prepare_generation(server.ChatCompletionRequest(**payload), pair, gamma=0)
        expected = generate_speculative(**arguments)
        assert response.json()["choices"][0]["message"]["content"] == pair.target.tokenizer.decode(expected.token_ids, skip_special_tokens=True)
        assert response.json()["choices"][0]["finish_reason"] == expected.finish_reason == "stop"
        assert client.get("/").json()["models"]["target"]["id"] == DEFAULT_DRAFT_MODEL
