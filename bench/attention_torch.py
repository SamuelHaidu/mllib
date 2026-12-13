"""The torch side of bench/attention.cpp: scaled_dot_product_attention, forward and backward, on an Intel GPU.

    python bench/attention_torch.py [B T H dh]     # default 32 256 4 64
"""

from common import args, median_ms, torch

B, T, H, dh = args(32, 256, 4, 64)
q, k, v = (torch.randn(B, H, T, dh, device="xpu", requires_grad=True) for _ in range(3))
do = torch.randn(B, H, T, dh, device="xpu")


def forward(_=None):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)


f = median_ms(forward)
b = median_ms(lambda o: torch.autograd.grad(o, (q, k, v), do), setup=forward)
print(f"torch attention {B}x{T}x{H}x{dh}: forward {f:.2f} ms  backward {b:.2f} ms  total {f + b:.2f} ms")
