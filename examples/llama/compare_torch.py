"""Trains the model of main.cpp in PyTorch: same initial weights, same batches, same optimizer.

    pip install torch --index-url https://download.pytorch.org/whl/xpu    # Intel GPU build
    pip install safetensors numpy
    ./build/release/llama                               # first: writes the initial weights
    python examples/llama/compare_torch.py              # plain PyTorch
    python examples/llama/compare_torch.py --hf         # Hugging Face's LlamaForCausalLM
    python examples/llama/compare_torch.py --generate "Once upon a time"   # weights trained by mllib

Takes the same key=value overrides as main.cpp. Keep batch x sequence out of 1025 .. 2048: torch's embedding
backward fails there on Iris Xe. Prints the speed and memory, and how far the loss
and gradient norm of every step are from mllib's.
"""

import argparse
import math
import os
import time
import tomllib
from pathlib import Path

import numpy as np

# Iris Xe has no fp64 and is below PyTorch's supported GPUs: emulate fp64, and keep compiled kernels on
# disk (the first run compiles them, which takes minutes; later runs start at once).
os.environ.setdefault("OverrideDefaultFP64Settings", "1")
os.environ.setdefault("IGC_EnableDPEmulation", "1")
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
os.environ.setdefault("SYCL_CACHE_DIR", str(Path("runs/.sycl_cache").resolve()))

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn


class RMSNorm(nn.Module):  # nn.RMSNorm's backward fails on Iris Xe ("tensor does not have a device")
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, d, heads, ff, eps):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(d, eps), RMSNorm(d, eps)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.gate, self.up = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, d = x.shape
        n = self.norm1(x)
        q, k, v = (m(n).view(B, T, self.heads, -1).transpose(1, 2) for m in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        n = self.norm2(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Llama(nn.Module):
    def __init__(self, c):
        super().__init__()
        m, T = c["model"], c["data"]["sequence"]
        self.embed = nn.Embedding(c["data"]["vocab"], m["d"])
        self.blocks = nn.ModuleList(Block(m["d"], m["heads"], m["ff"], m["norm_eps"]) for _ in range(m["layers"]))
        self.norm = RMSNorm(m["d"], m["norm_eps"])
        self.head = nn.Linear(m["d"], c["data"]["vocab"], bias=False)
        dh = m["d"] // m["heads"]
        angle = torch.outer(torch.arange(T).float(), m["rope_theta"] ** (-torch.arange(0, dh, 2).float() / dh))
        angle = torch.cat([angle, angle], -1)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, ids):
        x = self.embed(ids)
        T = ids.shape[1]
        for b in self.blocks:
            x = b(x, self.cos[:T], self.sin[:T])
        return self.head(self.norm(x))


# mllib stores a projection as [in, out] and packs gate and up into one matrix; PyTorch has [out, in].
PLAIN = {"embed": "embed", "norm": "norm", "head": "head", "block": "blocks.{}.",
         "norm1": "norm1", "norm2": "norm2", "q": "q", "k": "k", "v": "v", "o": "o",
         "gate": "gate", "up": "up", "down": "down"}
HF = {"embed": "model.embed_tokens", "norm": "model.norm", "head": "lm_head", "block": "model.layers.{}.",
      "norm1": "input_layernorm", "norm2": "post_attention_layernorm", "q": "self_attn.q_proj",
      "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
      "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def load_mllib(model, path, names, layers):
    w = load_file(path)
    out = {names["embed"]: w["embed.weight"], names["norm"]: w["norm.weight"], names["head"]: w["head.weight"].T}
    for i in range(layers):
        src, dst = f"blocks.{i}.", names["block"].format(i)
        for n in ("norm1", "norm2"):
            out[dst + names[n]] = w[f"{src}{n}.weight"]
        for n in ("q", "k", "v", "o"):
            out[dst + names[n]] = w[f"{src}{n}.weight"].T
        gate, up = w[src + "ffn.gate_up.weight"].chunk(2, 1)
        out |= {dst + names["gate"]: gate.T, dst + names["up"]: up.T,
                dst + names["down"]: w[src + "ffn.down.weight"].T}
    model.load_state_dict({k + ".weight": v.contiguous() for k, v in out.items()}, strict=True)


def build(c, hf):
    if not hf:
        return Llama(c), PLAIN, lambda m, ids: m(ids)
    from transformers import LlamaConfig, LlamaForCausalLM

    m = c["model"]
    config = LlamaConfig(
        vocab_size=c["data"]["vocab"], hidden_size=m["d"], intermediate_size=m["ff"],
        num_hidden_layers=m["layers"], num_attention_heads=m["heads"], num_key_value_heads=m["heads"],
        max_position_embeddings=c["data"]["sequence"], rms_norm_eps=m["norm_eps"], rope_theta=m["rope_theta"],
        tie_word_embeddings=False, use_cache=False, attn_implementation="sdpa")
    return LlamaForCausalLM(config), HF, lambda m, ids: m(input_ids=ids).logits


def windows(ids, batch, T, steps):
    """The batches of TokenWindows in main.cpp."""
    row = 0
    for _ in range(steps):
        starts = [(r * 2654435761 % 2**32) % (len(ids) - T) for r in range(row, row + batch)]
        row += batch
        rows = torch.from_numpy(np.stack([ids[s:s + T + 1] for s in starts])).long()
        yield rows[:, :-1], rows[:, 1:]


def config():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hf", action="store_true", help="Hugging Face's LlamaForCausalLM instead of plain PyTorch")
    p.add_argument("--generate", metavar="PROMPT", help="continue PROMPT with the weights trained by mllib")
    p.add_argument("overrides", nargs="*", metavar="key=value")
    a = p.parse_args()
    c = tomllib.loads(Path(__file__).with_name("llama.toml").read_text())
    for o in a.overrides:
        key, value = o.split("=", 1)
        section, name = key.split(".")
        c[section][name] = type(c[section][name])(value)
    return a, c


@torch.no_grad()
def generate(model, logits_of, c, prompt, device, tokens=180):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(c["run"]["dir"]) / "tokenizer.json"))
    ids = [0, *tok.encode(prompt).ids]
    torch.manual_seed(0)
    while len(ids) < min(tokens, c["data"]["sequence"]):
        logits = logits_of(model, torch.tensor([ids], device=device))[0, -1].float().cpu()
        top, at = logits.topk(40)
        ids.append(int(at[torch.multinomial((top / 0.8).softmax(-1), 1)]))
        if ids[-1] == 0:
            break
    print(tok.decode(ids))


def main():
    a, c = config()
    t, T, run = c["train"], c["data"]["sequence"], Path(c["run"]["dir"])
    device = torch.device({"igpu": "xpu"}.get(c["run"]["device"], c["run"]["device"]))
    model, names, logits_of = build(c, a.hf)
    load_mllib(model, run / ("weights.safetensors" if a.generate else "init.safetensors"), names, c["model"]["layers"])
    model.to(device)
    if a.generate:
        return generate(model, logits_of, c, a.generate, device)

    matrices = [p for n, p in model.named_parameters() if p.ndim == 2 and "embed" not in n]
    others = [p for n, p in model.named_parameters() if p.ndim != 2 or "embed" in n]
    opt = torch.optim.AdamW([{"params": matrices, "weight_decay": t["weight_decay"]},
                             {"params": others, "weight_decay": 0.0}],
                            lr=t["lr"], betas=(0.9, t["beta2"]), eps=1e-8, foreach=True)  # fused=True is 90 ms per step slower on Iris Xe
    xpu = device.type == "xpu"
    sync = torch.xpu.synchronize if xpu else lambda: None

    def loss_of(x, y):
        return F.cross_entropy(logits_of(model, x.to(device)).flatten(0, 1), y.to(device).flatten())

    data = load_file(c["data"]["file"])
    log, t0 = [], 0.0
    for s, (x, y) in enumerate(windows(data["train"].numpy(), t["batch"], T, t["steps"])):
        if s == t["warmup_steps"]:
            sync()
            if xpu:
                torch.xpu.reset_peak_memory_stats()
            t0 = time.perf_counter()
        loss = loss_of(x, y)
        loss.backward()
        # foreach=False: on Iris Xe torch._foreach_norm returns norms up to 2x too large (torch 2.12.1)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip_norm"], foreach=False)
        opt.step()
        opt.zero_grad(set_to_none=True)
        log.append((loss.item(), norm.item()))  # mllib reads both every step too
        if s % 100 == 0 or s + 1 == t["steps"]:
            print(f"step {s:5d}  loss {log[-1][0]:.4f}", flush=True)
    sync()
    ms = 1e3 * (time.perf_counter() - t0) / (t["steps"] - t["warmup_steps"])
    memory = torch.xpu.max_memory_allocated() / 2**20 if xpu else math.nan
    with torch.no_grad():
        val = np.mean([loss_of(x, y).item() for x, y in windows(data["val"].numpy(), t["batch"], T, t["val_batches"])])
    name = "Hugging Face" if a.hf else "PyTorch"
    print(f"{name}: {ms:.1f} ms/step  {1e3 * t['batch'] * T / ms:.0f} tokens/s  memory {memory:.0f} MiB  "
          f"validation loss {val:.4f}")

    ours = np.loadtxt(run / "mllib.csv", delimiter=",", skiprows=1, ndmin=2)[:, 1:]
    n = min(len(ours), len(log))
    diff = np.abs(ours[:n] / np.array(log)[:n] - 1)
    for k in sorted({1, 10, 100, n}):
        if k <= n:
            print(f"  largest relative difference from mllib, first {k} steps: "
                  f"loss {diff[:k, 0].max():.1e}  gradient norm {diff[:k, 1].max():.1e}")


if __name__ == "__main__":
    main()
