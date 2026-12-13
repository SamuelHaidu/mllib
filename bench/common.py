"""Imported first by the torch scripts: torch settings for Iris Xe, which must be set before torch loads."""

import os
import statistics
import sys
import time
from pathlib import Path

# Iris Xe has no fp64 and is below PyTorch's supported GPUs: emulate fp64, and keep compiled kernels on
# disk (the first run compiles them, which takes minutes; later runs start at once).
os.environ.setdefault("OverrideDefaultFP64Settings", "1")
os.environ.setdefault("IGC_EnableDPEmulation", "1")
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
os.environ.setdefault("SYCL_CACHE_DIR", str(Path("runs/.sycl_cache").resolve()))

import torch


def args(*defaults):
    """The integer command-line arguments, or the defaults if they are not all given."""
    given = sys.argv[1:]
    return [int(a) for a in given[: len(defaults)]] if len(given) >= len(defaults) else list(defaults)


def median_ms(run, setup=lambda: None, repeats=20):
    """Median wall time of run(setup()), waiting for the GPU before and after run."""
    ms = []
    for i in range(repeats + 2):
        state = setup()
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        run(state)
        torch.xpu.synchronize()
        if i >= 2:
            ms.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(ms)
