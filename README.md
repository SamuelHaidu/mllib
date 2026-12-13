# mllib: train small neural networks on a laptop iGPU, in C++20

mllib is a lean machine learning training library for **integrated GPUs**. It trains small models
(transformers, recurrent networks, MLPs) on the Intel Iris Xe graphics of an ordinary office
laptop: no CUDA, no PyTorch, no discrete GPU. It is made for independent research, learning and
hobby projects.

It is also an experiment in **LLM-assisted kernel engineering**: LLMs write the GPU assembly and
the backward passes, and tests and measurements decide what stays.

| The same nGPT training run (1,000 steps, batch 32) | Time | Final loss |
| --- | --- | --- |
| iGPU: Iris Xe, OpenCL + generated Xe assembly | **13 s** | 0.0379 |
| CPU: plain single-thread reference code | 5 min 43 s | 0.0379 |

Measured on one laptop chip, an Intel Core i7-1165G7, with `examples/ngpt_copy`. The CPU backend
is written to be correct, not fast: it is the reference the GPU is checked against, not a
benchmark of what the CPU can do.

## Why

Millions of cheap and office laptops have a GPU that sits idle. On the chip above we measure
about 1.7 TFLOP/s of fp32 on the iGPU, against 0.09 TFLOP/s on one CPU core. That is enough to
train small models, if little of it is wasted:

- **Zero copy.** CPU and iGPU share memory. A tensor is an offset into one arena that both see.
- **No autograd, no graph.** Every layer has a hand-written forward and backward. What you read is
  what runs, and the two can be fused and optimized together.
- **Generated assembly where it counts.** Matrix multiplications are Xe-LP machine code, produced
  by a small generator ([tools/isagen.cpp](tools/isagen.cpp)). The rest is OpenCL C.
- **Small enough to read.** One static library in plain C++20, with no ML dependencies.

## Built for LLM-assisted coding

Autograd and compilers exist largely because writing backward passes and GPU kernels by hand is
slow and error-prone. LLMs make the writing cheap. What remains is knowing whether the result is
correct and fast, so that is what the repository is built around:

1. **Write.** An LLM drafts a layer, its backward, or a kernel.
2. **Prove it correct.** `gradcheck` compares every backward with finite differences. Every iGPU
   op is compared with its CPU version. At start-up the runtime reads the kernels back from the
   driver to confirm that it loaded our assembly.
3. **Measure.** The built-in roofline profiler shows how far each kernel is from the hardware limit.
4. **Keep or reject, and remember why.** [opt/search.py](opt/search.py) records every idea with its
   before and after numbers, so a failed idea is not tried twice.

The first pass of this loop took a training step from about 69 ms to 19 ms. The whole history,
including the ideas that failed, is in [opt/plan.md](opt/plan.md). Nearly all the code here was
written with LLM assistance; [AGENTS.md](AGENTS.md) holds the rules that coding agents follow.

## Quick start

You need clang 18 or newer, CMake 3.25 or newer, and Ninja.

```sh
git clone https://github.com/SamuelHaidu/mllib.git
cd mllib
./scripts/setup_toolchain.sh          # iGPU assembler and headers (Ubuntu); skip for CPU only
cmake --workflow --preset release     # configure, build, test

./build/release/logreg                        # smoke test: logistic regression on the CPU
./build/release/ngpt_copy run.device=igpu     # a small transformer on the iGPU
```

The iGPU also needs Intel's OpenCL driver (`intel-opencl-icd` on Ubuntu). For Windows and manual
setup, see [iGPU toolchain](docs/vendoring.md#igpu-toolchain).

## Example: train a small network

```cpp
#include <cstdio>
#include <memory>

#include "ml/ml.hpp"

class Mlp final : public ml::Model {
public:
    Mlp() : Model("mlp") {
        net_ = &add_module<ml::Sequential>("net");
        net_->add<ml::Dense>(2, 32);
        net_->add<ml::GELU>();
        net_->add<ml::Dense>(32, 1);
        net_->add<ml::Sigmoid>();
    }
    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor p  = (*net_)(b.get("x"), ctx);              // forward
        ml::Tensor       dp = ctx.ws->take(p.shape());
        const float      loss = ml::ops::bce(p, b.get("y"), {}, dp);  // loss and its gradient
        ml::Tensor       no_dx;                                       // inputs need no gradient
        net_->backward(dp, no_dx, ctx);                               // backward
        ml::Logs logs;
        logs.set("loss", loss);
        logs.set("acc", ml::ops::binary_accuracy(p, b.get("y")));
        return logs;
    }

private:
    ml::Sequential* net_;
};

int main() {
    // y = 1 when x0 and x1 have the same sign (a continuous XOR)
    ml::Rng    rng(1);
    ml::Tensor x = ml::Tensor::empty({4096, 2}), y = ml::Tensor::empty({4096, 1});
    for (int i = 0; i < 4096; ++i) {
        const double a = rng.normal(), b = rng.normal();
        x.f32()[2 * i]     = static_cast<float>(a);
        x.f32()[2 * i + 1] = static_cast<float>(b);
        y.f32()[i]         = a * b > 0 ? 1.0F : 0.0F;
    }
    ml::ArrayDataset train({{"x", x}, {"y", y}}, /*batch=*/64, /*shuffle=*/true);

    Mlp model;
    model.compile({.device = ml::Device::igpu(), .optimizer = std::make_shared<ml::Adam>(1e-2F)});
    model.fit(train, {.epochs = 10});
    model.save_weights("mlp.safetensors");  // opens in PyTorch, JAX and NumPy
}
```

Use `ml::Device::cpu()` to run it without an iGPU. To build it in your own CMake project:

```cmake
add_subdirectory(third_party/mllib)
target_link_libraries(my_experiment PRIVATE ml::ml)
```

## What is included

| Area | Contents |
| --- | --- |
| Transformers | Llama-style block (RoPE, RMSNorm, SwiGLU, KV cache), nGPT normalized transformer, sliding-window attention |
| Recurrent models | Gated linear recurrent units (LRU, RG-LRU as in Griffin), real and complex |
| Mixture of experts | Top-1 router over two experts, with load balancing |
| Optimizers | Adam, AdamW, Muon, Riemannian Adam on the unit sphere, learning-rate schedules |
| Training | Keras-style `fit` / `evaluate` / callbacks, TOML config, resumable runs, safetensors checkpoints |
| Tools | Roofline profiler for CPU and iGPU, gradient checker, kernel optimization log |

The [examples](examples) train a logistic regression, a sequence-copy transformer, an induction-head
benchmark, a transformer that learns integer arithmetic, and a standard Llama with a script that
trains the same model in PyTorch, to compare speed, memory and results.

## Documentation

- [User guide](docs/guide.md): data, models, training, writing a layer, the profiler.
- [API reference](docs/reference.md): every class and function, and what does not exist yet.
- [Use it in your project](docs/vendoring.md): CMake, installing, the iGPU toolchain.
- [Kernel optimization log](opt/plan.md): what made training faster, and what did not.

## Limits today

- The iGPU backend is for Intel Xe-LP (Iris Xe) only, with at most 4 GB of GPU memory. It has been
  measured on one chip, the i7-1165G7.
- Linux is the tested platform. Windows support (clang with the MSVC libraries) is new and untested.
- Numbers are fp32 only: no fp16 or int8 yet.
- Sizes that are multiples of 32 (width, vocabulary) are the fastest; others use a slower kernel for
  the edges. Attention is fast at any sequence length from 32 tokens on.
- This is research code. The API can change.

## FAQ

**Can I train a neural network without an NVIDIA GPU?**
Yes. mllib trains on Intel Iris Xe integrated graphics through OpenCL, or on the CPU. It does not
use CUDA.

**How large a model can I train?**
Think small: models for research questions, toy tasks and learning, not large language models. All
weights, gradients, optimizer state and activations must fit in the GPU arena: 1 GB by default, up
to 4 GB with `ML_IGPU_ARENA_MB`.

**Do I have to write backward passes myself?**
Only for new layers. The included ones have theirs, and `Sequential` chains them for you. For a new
layer, you or your LLM write the backward and `gradcheck` tells you whether it is right.

**Is this Apache Spark MLlib?**
No, the projects are unrelated. Spark MLlib is for distributed machine learning on clusters. This
mllib trains small neural networks on one laptop.

## References

- [nGPT: Normalized Transformer with Representation Learning on the Hypersphere](https://arxiv.org/abs/2410.01131)
- [Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models](https://arxiv.org/abs/2402.19427)
- [Resurrecting Recurrent Neural Networks for Long Sequences](https://arxiv.org/abs/2303.06349) (LRU)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- [AdaCos: Adaptively Scaling Cosine Logits for Effectively Learning Deep Face Representations](https://arxiv.org/abs/1905.00292)
