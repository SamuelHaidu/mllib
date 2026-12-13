"""The torch side of bench/embedding.cpp: the backward pass of F.embedding on an Intel GPU.

    python bench/embedding_torch.py [tokens vocab d]     # default 8192 1024 256
"""

import os
import statistics
import sys
import time
from pathlib import Path

# Iris Xe workarounds, see examples/llama/compare_torch.py. The first run compiles for minutes.
os.environ.setdefault("OverrideDefaultFP64Settings", "1")
os.environ.setdefault("IGC_EnableDPEmulation", "1")
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
os.environ.setdefault("SYCL_CACHE_DIR", str(Path("runs/.sycl_cache").resolve()))

import torch
import torch.nn.functional as F

n, vocab, d = map(int, sys.argv[1:4]) if len(sys.argv) > 3 else (8192, 1024, 256)
u = [(i * 2654435761 % 2**32) / 2**32 for i in range(n)]
ids = torch.tensor([int(vocab**x) - 1 for x in u], device="xpu")
table = torch.randn(vocab, d, device="xpu", requires_grad=True)
dy = torch.randn(n, d, device="xpu")

ms = []
for i in range(32):
    y = F.embedding(ids, table)
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    torch.autograd.grad(y, table, dy)
    torch.xpu.synchronize()
    if i >= 2:
        ms.append(1e3 * (time.perf_counter() - t0))
print(f"torch embedding backward, {n} tokens, vocab {vocab}, d {d}: {statistics.median(ms):.3f} ms")
