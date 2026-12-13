"""The torch side of bench/optimizer.cpp: clip_grad_norm_ and AdamW (foreach: the fastest one on Iris Xe).

    python bench/optimizer_torch.py [d ff vocab layers]     # default 256 704 1024 2
"""

from common import args, median_ms, torch

d, ff, vocab, layers = args(256, 704, 1024, 2)
shapes = [(vocab, d), (d, vocab), (d,)] + layers * [(d, d)] * 4 + layers * [(d, ff), (d, ff), (ff, d), (d,), (d,)]
params = [torch.randn(*s, device="xpu", requires_grad=True) for s in shapes]
for p in params:
    p.grad = torch.randn_like(p)
opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1, foreach=True)
# foreach=False: on Iris Xe torch._foreach_norm returns norms up to 2x too large (torch 2.12.1)
norm = median_ms(lambda _: torch.nn.utils.clip_grad_norm_(params, 1e9, foreach=False).item())
adam = median_ms(lambda _: opt.step())
print(f"torch optimizer, {len(shapes)} tensors: clip {norm:.3f} ms  AdamW {adam:.3f} ms  total {norm + adam:.3f} ms")
