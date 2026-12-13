"""The torch side of bench/embedding.cpp: the backward pass of F.embedding on an Intel GPU.

    python bench/embedding_torch.py [tokens vocab d]     # default 8192 1024 256
"""

from common import args, median_ms, torch

n, vocab, d = args(8192, 1024, 256)
u = [(i * 2654435761 % 2**32) / 2**32 for i in range(n)]
ids = torch.tensor([int(vocab**x) - 1 for x in u], device="xpu")
table = torch.randn(vocab, d, device="xpu", requires_grad=True)
dy = torch.randn(n, d, device="xpu")
ms = median_ms(lambda y: torch.autograd.grad(y, table, dy), setup=lambda: torch.nn.functional.embedding(ids, table))
print(f"torch embedding backward, {n} tokens, vocab {vocab}, d {d}: {ms:.3f} ms")
