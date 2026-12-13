"""The torch side of bench/rmsnorm.cpp: RMSNorm as Hugging Face's Llama writes it, forward and backward, on an
Intel GPU. (torch's built-in rms_norm fails in the backward on Iris Xe.)

    python bench/rmsnorm_torch.py [rows d]     # default 8192 256
"""

from common import args, median_ms, torch

m, n = args(8192, 256)
x = torch.randn(m, n, device="xpu", requires_grad=True)
w = torch.randn(n, device="xpu", requires_grad=True)
dy = torch.randn(m, n, device="xpu")


def forward(_=None):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5))


f = median_ms(forward)
b = median_ms(lambda y: torch.autograd.grad(y, (x, w), dy), setup=forward)
print(f"torch RMSNorm {m}x{n}: forward {f:.3f} ms  backward {b:.3f} ms  total {f + b:.3f} ms")
