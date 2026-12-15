"""Configured once at startup, before importing a study."""

import time
import torch

DEVICE = "cpu"
ROOT = OUT = SEAL = MODEL_HASH = None
EXTRA = ("small", "loopt", "loopq", "llama", "olmo", "parsmall")


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def timer(fn):
    sync()
    start = time.perf_counter_ns()
    result = fn()
    sync()
    return result, (time.perf_counter_ns() - start) / 1e6


def backend(tag, payload):
    import additional
    import original

    return additional if tag in payload["new"] else original
