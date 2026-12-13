"""The torch side of bench/attention.cpp: scaled_dot_product_attention, forward and backward, on an Intel GPU.

    python bench/attention_torch.py [B T H dh]     # default 32 256 4 64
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

B, T, H, dh = map(int, sys.argv[1:5]) if len(sys.argv) > 4 else (32, 256, 4, 64)
q, k, v = (torch.randn(B, H, T, dh, device="xpu", requires_grad=True) for _ in range(3))
do = torch.randn(B, H, T, dh, device="xpu")

fwd, bwd = [], []
for i in range(12):
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.xpu.synchronize()
    t1 = time.perf_counter()
    torch.autograd.grad(o, (q, k, v), do)
    torch.xpu.synchronize()
    if i >= 2:
        fwd.append(1e3 * (t1 - t0))
        bwd.append(1e3 * (time.perf_counter() - t1))
f, b = statistics.median(fwd), statistics.median(bwd)
print(f"torch attention {B}x{T}x{H}x{dh}: forward {f:.2f} ms  backward {b:.2f} ms  total {f + b:.2f} ms")
