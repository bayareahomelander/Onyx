"""CUDA device selection and graph-capture setup."""

import gc
from contextlib import contextmanager

import torch


def require_cuda() -> torch.device:
    """Return cuda:0 or fail instead of silently using the CPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("Onyx CUDA requires an NVIDIA GPU available to PyTorch")
    return torch.device("cuda:0")


@contextmanager
def graph_capture_setup():
    """Keep the garbage collection before every CUDA graph capture cheap.

    torch.cuda.graph runs a full gc.collect() before each capture. A loaded
    server tracks hundreds of thousands of objects, and walking all of them for
    each of several hundred captures took most of graph setup. Collections skip
    frozen objects, so each one covers only what setup itself has created.
    """
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()
