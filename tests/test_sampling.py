from types import SimpleNamespace
import sys

import numpy as np
import pytest

from tests.test_compile_metrics import import_speculative_with_fake_mlx


@pytest.fixture(autouse=True)
def release_simulated_mlx_modules():
    yield
    sys.modules.pop("onyx.speculative", None)
    sys.modules.pop("onyx.cache", None)


def softmax(logits, axis=-1):
    exponentials = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


@pytest.fixture
def sampler(monkeypatch):
    speculative = import_speculative_with_fake_mlx(monkeypatch)
    sampled_from = []

    def categorical(logits):
        # Gumbel-max sampling without the noise: the most probable choice.
        sampled_from.append(np.array(logits))
        return np.argmax(logits, axis=-1)

    operations = {
        "float32": np.float32,
        "max": np.max, "softmax": softmax, "argsort": np.argsort, "cumsum": np.cumsum,
        "take_along_axis": np.take_along_axis, "where": np.where, "full": np.full,
        "random": SimpleNamespace(categorical=categorical),
    }
    for name, operation in operations.items():
        monkeypatch.setattr(speculative.mx, name, operation, raising=False)
    return speculative.SpeculativeEngine(lazy_load=True, use_compile=False), sampled_from


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("top_p", [1.0, 0.9])
@pytest.mark.parametrize("temperature", [1e-45, 1e-40, 1e-38, float(np.finfo(np.float32).tiny)])
def test_tiny_temperature_samples_the_most_likely_token(sampler, dtype, temperature, top_p):
    engine, sampled_from = sampler
    # Divided by a tiny temperature, float32 logits would overflow to +inf and
    # tie (making softmax NaN), and float16 logits without upcasting would
    # underflow the divisor to 0.0 (turning 0.0 / 0.0 at the winner into NaN).
    logits = np.array([[29.0, 30.5, -np.inf, 12.0]], dtype=dtype)

    with np.errstate(over="ignore"):
        token = engine._sample_token(logits, temperature=temperature, top_p=top_p)

    assert token.tolist() == [1]
    assert sampled_from and not any(np.isnan(scores).any() for scores in sampled_from)


def test_temperature_still_scales_distances_from_the_largest_logit(sampler):
    engine, sampled_from = sampler
    logits = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

    engine._sample_token(logits, temperature=0.5)

    # The same distribution as logits / temperature, shifted by a constant.
    np.testing.assert_allclose(sampled_from[0], [[-4.0, -2.0, 0.0]])
