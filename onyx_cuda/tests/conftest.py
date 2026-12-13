"""Serial CUDA ownership, hardware selection, and CUDA memory cleanup checks."""

import gc

import pytest
import torch


@pytest.fixture(autouse=True)
def isolate_model_selection(monkeypatch):
    """The regression suite always starts with bundled, pinned models."""
    from onyx_cuda.config import MODEL_ENVIRONMENT_VARIABLES

    for name in (*MODEL_ENVIRONMENT_VARIABLES, "ONYX_MAX_CONTEXT_TOKENS", "ONYX_MAX_OUTPUT_TOKENS",
                 "ONYX_MAX_ACTIVE_REQUESTS", "ONYX_STREAM_BUFFER_CHUNKS", "ONYX_SPECULATIVE_MODE", "ONYX_GREEDY_BACKEND",
                 "ONYX_REPLAY_BACKEND", "ONYX_DRAFT_BACKEND", "ONYX_VRAM_GUARD"):
        monkeypatch.delenv(name, raising=False)


def pytest_addoption(parser):
    parser.addoption("--require-cuda", action="store_true", help="Fail if CUDA is unavailable")
    parser.addoption("--target-model", default=None, help="Target model ID for decoupled GPU tests")
    parser.addoption("--target-revision", default=None, help="Target model revision for decoupled GPU tests")
    parser.addoption("--draft-model", default=None, help="Draft model ID for decoupled GPU tests")
    parser.addoption("--draft-revision", default=None, help="Draft model revision for decoupled GPU tests")


def _validate_cli_revision(value: str | None, option: str) -> str | None:
    if value is not None and (not isinstance(value, str) or not value.strip() or value != value.strip()):
        raise ValueError(f"{option} must be a nonempty string without surrounding whitespace")
    return value


def _gpu_selection_from_config(config):
    from onyx_cuda.config import DEFAULT_DRAFT_MODEL, DEFAULT_TARGET_MODEL, ModelSelection, validate_model_id
    from onyx_cuda.revisions import MODEL_REVISIONS

    target_model = config.getoption("--target-model")
    target_revision = _validate_cli_revision(config.getoption("--target-revision"), "--target-revision")
    draft_model = config.getoption("--draft-model")
    draft_revision = _validate_cli_revision(config.getoption("--draft-revision"), "--draft-revision")
    target = validate_model_id(target_model if target_model is not None else DEFAULT_TARGET_MODEL)
    draft = validate_model_id(draft_model if draft_model is not None else DEFAULT_DRAFT_MODEL)
    return ModelSelection(
        target,
        target_revision if target_revision is not None else MODEL_REVISIONS.get(target),
        draft,
        draft_revision if draft_revision is not None else MODEL_REVISIONS.get(draft),
    )


def _is_default_gpu_selection(selection) -> bool:
    from onyx_cuda.config import DEFAULT_DRAFT_MODEL, DEFAULT_TARGET_MODEL
    from onyx_cuda.revisions import MODEL_REVISIONS

    return (
        selection.target_model == DEFAULT_TARGET_MODEL
        and selection.target_revision == MODEL_REVISIONS.get(DEFAULT_TARGET_MODEL)
        and selection.draft_model == DEFAULT_DRAFT_MODEL
        and selection.draft_revision == MODEL_REVISIONS.get(DEFAULT_DRAFT_MODEL)
    )


def pytest_configure(config):
    if config.getoption("--require-cuda") and not torch.cuda.is_available():
        raise pytest.UsageError("--require-cuda needs an NVIDIA GPU and a CUDA PyTorch build")
    try:
        _gpu_selection_from_config(config)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error


def pytest_collection_modifyitems(config, items):
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason="requires NVIDIA CUDA; use --require-cuda to enforce the GPU gate")
        for item in items:
            if item.get_closest_marker("gpu"):
                item.add_marker(skip)
        return
    selection = _gpu_selection_from_config(config)
    if not _is_default_gpu_selection(selection):
        skip_8b = pytest.mark.skip(
            reason=(
                f"requires the default 8B release-gate pair "
                f"(overridden with {selection.target_model} + {selection.draft_model})"
            )
        )
        for item in items:
            if item.get_closest_marker("gpu_8b"):
                item.add_marker(skip_8b)


def _collect_cuda():
    # empty_cache alone cannot release tensors retained by Python reference cycles.
    gc.collect()
    torch.cuda.synchronize()
    # PyTorch 2.6 retains an 8.125 MiB cuBLAS workspace per handle even after
    # every tensor is gone. Release this test-only cache before checking zero
    # growth; production generation keeps its normal workspace caching.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()


def pytest_runtest_setup(item):
    if item.get_closest_marker("gpu") and torch.cuda.is_available():
        _collect_cuda()
        item._onyx_allocated_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    try:
        return (yield)
    finally:
        if hasattr(item, "_onyx_allocated_before"):
            # Run AFTER fixture finalizers, including monkeypatch undo, so their
            # closures no longer keep models alive when the next test loads a pair.
            _collect_cuda()
            after = torch.cuda.memory_allocated()
            before = item._onyx_allocated_before
            # Failed tests can retain tensors in pytest's traceback; preserve the
            # original failure instead of adding a misleading cleanup failure.
            if getattr(item, "_onyx_call_passed", False):
                assert after == before, f"CUDA tensors survived test teardown: {before} -> {after} bytes"


@pytest.fixture
def gpu_model_selection(request):
    return _gpu_selection_from_config(request.config)


@pytest.fixture
def record_model_revision():
    from onyx_cuda.revisions import MODEL_REVISIONS

    def record(model_id, loaded, *, expected_revision=None):
        expected = expected_revision if expected_revision is not None else MODEL_REVISIONS.get(model_id)
        if expected is not None:
            assert loaded.revision == expected
        assert len(loaded.revision) == 40
        assert loaded.model.config._commit_hash == loaded.revision

    return record


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "call":
        item._onyx_call_passed = report.passed
    return report
