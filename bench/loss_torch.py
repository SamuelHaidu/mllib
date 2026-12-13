"""The torch side of bench/loss.cpp: F.cross_entropy, value and gradient, on an Intel GPU.

    python bench/loss_torch.py [rows vocab]     # default 8192 1024
"""

from common import args, median_ms, torch

m, V = args(8192, 1024)
logits = torch.randn(m, V, device="xpu", requires_grad=True)
target = torch.arange(m, device="xpu") * 7919 % V


def step(_):
    loss = torch.nn.functional.cross_entropy(logits, target)
    torch.autograd.grad(loss, logits)
    return loss.item()


print(f"torch cross-entropy {m}x{V}: {median_ms(step):.3f} ms")
