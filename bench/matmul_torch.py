"""The torch side of bench/matmul.cpp: the three matrix products of a Linear layer on an Intel GPU (oneDNN).

    python bench/matmul_torch.py [rows in out]     # default: a sweep
"""

from common import args, median_ms, torch

SIZES = [(128, 128), (256, 256), (256, 1408), (704, 256), (512, 512), (512, 2816), (1408, 512), (1024, 1024),
         (1024, 5632)]
one = args(0, 0, 0)
print("torch matmul, ms and GFLOP/s\n  rows     in    out      y = x W         dx = dy W^T       dW = x^T dy")
for m, i, o in [one] if one[0] else [(m, i, o) for m in (512, 2048, 8192) for i, o in SIZES]:
    x, w, dy = (torch.randn(*s, device="xpu") for s in ((m, i), (i, o), (m, o)))
    ms = [median_ms(lambda _: f(), repeats=7) for f in (lambda: x @ w, lambda: dy @ w.T, lambda: x.T @ dy)]
    print(f"{m:6d} {i:6d} {o:6d}" + "".join(f" {t:9.2f} ms {2 * m * i * o / t / 1e6:5.0f}" for t in ms), flush=True)
