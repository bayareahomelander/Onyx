import gc
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import onyx_cuda.draft_backend as draft_backend
import onyx_cuda.replay_backend as replay_backend
from onyx_cuda.device import graph_capture_setup, require_cuda
from onyx_cuda.generation import generate_tokens
from onyx_cuda.prefill import prefill


@pytest.mark.gpu
def test_require_cuda_returns_first_cuda_device():
    assert require_cuda() == torch.device("cuda:0")


def test_require_cuda_fails_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="requires an NVIDIA GPU"):
        require_cuda()


def test_graph_capture_setup_leaves_existing_objects_out_of_collections():
    class Node:
        pass

    def tracked():
        return len(gc.get_objects())

    frozen, existing = gc.get_freeze_count(), tracked()
    with pytest.raises(RuntimeError, match="capture failed"):
        with graph_capture_setup():
            # What torch.cuda.graph's gc.collect() has to walk before each capture.
            assert tracked() < existing / 10
            node = Node()
            node.self = node
            del node
            assert gc.collect() >= 1  # Garbage from setup itself is still collected.
            raise RuntimeError("capture failed")
    assert gc.get_freeze_count() <= frozen and tracked() > existing / 2


@pytest.mark.parametrize("backend", ["recovery", "draft"])
def test_graph_backends_capture_inside_graph_capture_setup(monkeypatch, backend):
    frozen = []
    existing = len(gc.get_objects())

    def capture(*_):
        frozen.append(len(gc.get_objects()) < existing / 10)

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, hidden_size=64,
                                   intermediate_size=128, num_hidden_layers=1)
    if backend == "recovery":
        monkeypatch.setattr(replay_backend, "_probe_sdpa_math_bmm", lambda *_: True)
        monkeypatch.setattr(replay_backend.GraphReplayBackend, "_build_stage_width", capture)
        replay_backend.GraphReplayBackend(model, verify=False)
    else:
        monkeypatch.setattr(draft_backend, "triton_available", lambda head_dim: False)
        monkeypatch.setattr(draft_backend.GraphDraftBackend, "_allocate", capture)
        monkeypatch.setattr(draft_backend.GraphDraftBackend, "_capture", capture)
        draft_backend.GraphDraftBackend(model, 256)
    assert frozen and all(frozen)
    assert len(gc.get_objects()) > existing / 2


def test_prefill_fails_with_cpu_model():
    with pytest.raises(RuntimeError, match="requires a model on CUDA"):
        prefill(torch.nn.Linear(1, 1), [0])


def test_generate_tokens_rejects_invalid_options_before_generation():
    cases = [
        ({"max_tokens": 0}, "max_tokens"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.1}, "top_p"),
        ({"top_p": float("nan")}, "top_p"),
        ({"seed": 1.5}, "seed"),
    ]
    for overrides, message in cases:
        options = {"max_tokens": 1, "eos_token_ids": [], **overrides}
        with pytest.raises(ValueError, match=message):
            generate_tokens(torch.nn.Linear(1, 1), [0], **options)

    with pytest.raises(ValueError, match="token_byte_vocabulary"):
        generate_tokens(
            torch.nn.Linear(1, 1),
            [0],
            max_tokens=1,
            eos_token_ids=[],
            regex="CUDA",
        )

    with pytest.raises(ValueError, match="token_byte_vocabulary"):
        generate_tokens(
            torch.nn.Linear(1, 1),
            [0],
            max_tokens=1,
            eos_token_ids=[],
            json_schema='{"type":"object"}',
        )
