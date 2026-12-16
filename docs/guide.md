# mllib user guide

mllib is a lean C++20 training library. It gives you a Keras-style workflow (model, fit,
progress bar, CSV log, checkpoints, resume, config files) around layers whose forward and
backward you write by hand. There is no autograd and no graph: what you write is what runs.

This guide shows how to use it. `docs/reference.md` lists every class and function that
exists today.

## 1. Build and check

```sh
cd mllib
cmake --workflow --preset release   # configure, build, test: the everyday loop
cmake --workflow --preset check     # also the format check and use from another project
cmake --workflow --preset asan      # tests under ASan / UBSan (Linux)
cmake --build --preset format       # apply clang-format
cmake --build --preset lint         # clang-tidy
```

The commands are the same on Linux and Windows. `format` and `lint` need one configured build
(`cmake --preset release`). Builds go to `build/release` and `build/asan`. Toolchain: clang >= 18,
CMake >= 3.25, Ninja; on Windows also the Visual Studio Build Tools, whose standard library and
SDK clang uses. The first `clang++` found is used unless `CXX` is set. By default the code is compiled with `-march=native`
(`-DML_NATIVE=OFF` to disable).

Using the library from another CMake project (more in [vendoring.md](vendoring.md)):

```cmake
add_subdirectory(third_party/mllib)
target_link_libraries(my_app PRIVATE ml::ml)
```

```cpp
#include "ml/ml.hpp"   // everything
```

## 2. The smoke test: logistic regression

```sh
./build/release/logreg                                   # uses examples/logreg/logreg.toml
./build/release/logreg train.epochs=20 train.lr=3e-3     # override any key
./build/release/logreg my.toml run.dir=runs/other        # another config file + overrides
```

Output:

```
Model: logreg
...
Epoch 1/10
62/62 [==============================] - 0s - 0.6ms/step - loss: 0.3733 - acc: 0.8456 - lr: 0.0100 - grad_norm: 0.1419 - val_loss: 0.3396 - val_acc: 0.8451
```

Running the same command again with the same `run.dir` resumes from the last checkpoint.
The source (`examples/logreg/main.cpp`, about 150 lines) is the template for a new program.

## 3. The four pieces of a training program

### 3.1 Config

```toml
# my.toml
[run]
dir = "runs/exp1"
seed = 1

[train]
epochs = 10
lr = 1e-3
```

```cpp
const ml::Config cfg = ml::Config::from_args(argc, argv, "default.toml");
const auto lr     = cfg.get<float>("train.lr");          // required
const auto epochs = cfg.get<int>("train.epochs", 10);    // with a default
cfg.check_unused();                                      // a typo becomes an error
```

- `argv[1]` may be a `.toml` file; every other argument is `key=value` or `--key=value`.
  Without a file argument, `default_file` is loaded.
- Types: `std::string`, `int`, `std::int64_t`, `float`, `double`, `bool` (`true/false/1/0`).
- `check_unused()` fails on any key that no `get` read, so `train.epcohs=5` stops the
  program instead of being silently ignored. Call it after reading every key.
- Supported syntax: `[section]`, `key = value`, quotes optional for strings, `#` comments.
  No arrays or inline tables.

### 3.2 Data

A step receives a `Batch`: named tensors.

```cpp
ml::Tensor x = ml::Tensor::empty({n, d});    // fill x.f32()[i * d + j]
ml::Tensor y = ml::Tensor::empty({n, 1});

ml::ArrayDataset train({{"x", x.slice_rows(n_val, n)}, {"y", y.slice_rows(n_val, n)}},
                       /*batch=*/256, /*shuffle=*/true, /*seed=*/1);
ml::ArrayDataset val({{"x", x.slice_rows(0, n_val)}, {"y", y.slice_rows(0, n_val)}},
                     256, /*shuffle=*/false);
```

`ArrayDataset` samples the same rows from every array, reshuffles each epoch, and drops the
last partial batch (fixed shapes, no allocation per step). Its batch buffers are reused: a
batch is valid until the next `next()`.

For other sources (files, a generator, self-play), derive from `ml::Dataset`:

```cpp
class MyData final : public ml::Dataset {
public:
    std::int64_t steps_per_epoch() override { return 1000; }
    ml::Batch next() override {
        // fill preallocated tensors, then
        ml::Batch b;
        b.set("x", x_).set("y", y_);
        return b;
    }
    void on_epoch_end() override {}   // optional
private:
    ml::Tensor x_ = ml::Tensor::empty({64, 16}), y_ = ml::Tensor::empty({64, 1});
};
```

### 3.3 Model

Subclass `ml::Model`, build the layers in the constructor, and write the steps.

```cpp
class Mlp final : public ml::Model {
public:
    Mlp(int in, int hidden) : Model("mlp") {
        l1_  = &add_module<ml::Dense>("l1", in, hidden);
        act_ = &add_module<ml::Sigmoid>("act");
        l2_  = &add_module<ml::Dense>("l2", hidden, 1);
        out_ = &add_module<ml::Sigmoid>("out");
    }

    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor& y = b.get("y");
        // forward: layer(x, ctx) allocates the output from the step workspace
        const ml::Tensor h  = (*act_)((*l1_)(b.get("x"), ctx), ctx);
        const ml::Tensor z  = (*l2_)(h, ctx);
        const ml::Tensor p  = (*out_)(z, ctx);
        // loss: value and gradient in one call
        ml::Tensor dp = ctx.ws->take(p.shape());
        const float loss = ml::ops::bce(p, y, {}, dp);
        // backward in reverse order
        ml::Tensor dz = ctx.ws->take(z.shape());   out_->backward(dp, dz, ctx);
        ml::Tensor dh = ctx.ws->take(h.shape());   l2_->backward(dz, dh, ctx);
        ml::Tensor dh_pre = ctx.ws->take(h.shape()); act_->backward(dh, dh_pre, ctx);
        ml::Tensor none;                           l1_->backward(dh_pre, none, ctx);

        ml::Logs logs;
        logs.set("loss", loss);
        logs.set("acc", ml::ops::binary_accuracy(p, y));
        return logs;
    }

    ml::Logs test_step(const ml::Batch& b, ml::Context& ctx) override { ... }   // forward + metrics
    ml::Batch predict_step(const ml::Batch& b, ml::Context& ctx) override { ... } // forward only

private:
    ml::Dense *l1_, *l2_;
    ml::Sigmoid *act_, *out_;
};
```

What you need to know about a step:

- `ctx.ws` is the step workspace. Everything taken from it is valid until the next step; the
  base class resets it before each `train_on_batch` / `test_on_batch` / `predict_on_batch`.
  After the first few steps it no longer allocates.
- `ctx.training` is true only inside `train_step`. Layers save what their backward needs
  only when it is true.
- `backward(dy, dx, ctx)` writes `dx` (pass an empty `Tensor` to skip it, e.g. for the first
  layer) and **adds** into the parameter gradients. The base class zeroes the gradients
  after each optimizer step, so you never zero them yourself.
- Do not call the optimizer in `train_step`: `train_on_batch` calls it after your step
  (clip, Adam update, zero grads) and adds `lr` and `grad_norm` to the logs.
- The same chain of layers with the same layout can also be built as `ml::Sequential`, which
  saves activations and runs backward in reverse for you:

  ```cpp
  seq_ = &add_module<ml::Sequential>("net");
  seq_->add<ml::Dense>(in, hidden);
  seq_->add<ml::Sigmoid>();
  seq_->add<ml::Dense>(hidden, 1);
  ```

### 3.4 Compile, fit, evaluate

```cpp
Mlp model(32, 64);
model.compile({.optimizer = std::make_shared<ml::Adam>(1e-3F), .seed = 1});
model.summary();                          // Keras-style table of layers and parameters

const ml::Run run(cfg.get<std::string>("run.dir"), cfg);
run.resume(model);                        // loads last.safetensors if it exists
model.fit(train, {.epochs = epochs, .callbacks = run.callbacks(), .validation = &val});

const ml::Logs v = model.evaluate(val);   // means of test_step logs
```

- `compile` allocates and initializes the parameters (seeded) and binds the optimizer.
- `fit(train, opts)`: `epochs` is the total, so after resuming at epoch 3 with
  `epochs = 5`, it trains epochs 4 and 5. `steps_per_epoch = 0` means the dataset's.
  Validation metrics appear as `val_<name>`.
- Without callbacks, `fit` shows a progress bar only. `run.callbacks()` adds the CSV log and
  checkpoints.
- Lower level, for custom loops: `train_on_batch(b)`, `test_on_batch(b)`,
  `predict_on_batch(b)` (outputs live in the workspace until the next call).
- A callback can stop training by setting `model.stop_training = true`.

## 4. Optimizer and learning-rate schedules

```cpp
auto sched = std::make_shared<ml::CosineRestarts>(ml::CosineRestartsConfig{
    .peak_lr = 1e-3F, .min_lr = 1e-4F, .warmup = 200,
    .cycle = 2000, .cycle_mult = 1.5F, .peak_decay = 0.8F});
auto adam = std::make_shared<ml::Adam>(sched, ml::AdamConfig{
    .weight_decay = 0.01F, .clip_norm = 1.0F});
model.compile({.optimizer = adam});
```

- `Adam(float lr)` is a constant learning rate.
- `CosineRestarts`: linear warmup, then cosine cycles from the peak to `min_lr`; each new
  cycle is `cycle_mult` times longer and its peak `peak_decay` times lower.
- `weight_decay` is decoupled (AdamW) and applies only to parameters declared with
  `decay = true` (e.g. Euclidean `Dense` weights, not biases). Sphere parameters never get
  weight decay.
- `clip_norm` clips the global gradient norm.
- Parameters on the unit sphere (`Manifold::SphereRows` / `SphereCols`) automatically get the
  Riemannian step: gradient projected onto the tangent space, Adam step, then renormalized
  onto the sphere. No special code in the layer.

## 5. Runs and checkpoints

A run directory holds everything about one experiment:

| File | Content |
| --- | --- |
| `config.toml` | Resolved config of the first start, defaults included |
| `config.resumed.toml` | Resolved config of the latest resume |
| `log.csv` | One row per epoch: epoch, every train log, every `val_` log, time. Appended on resume |
| `last.safetensors` | Full state of the last epoch: the resume point |
| `checkpoints/epoch_N.safetensors` | Full state per epoch, last 3 kept |

Checkpoints are **safetensors**, so PyTorch, JAX, numpy, or plain Python can read them:

| Key | Content |
| --- | --- |
| `dense.weight`, `dense.bias`, ... | Weights, dotted names from the module tree |
| `optim.exp_avg.<param>` | Adam first moment (PyTorch's name) |
| `optim.exp_avg_sq.<param>` | Adam second moment |
| `__metadata__` | `format`, `format_version`, `model`, `epoch`, `optim`, `optim.step`, Adam hyperparameters |

```python
from safetensors.numpy import load_file
state = load_file("runs/logreg/last.safetensors")
w = state["dense.weight"]
```

- `model.save(path)` / `model.load(path)`: full state. Loading resumes exactly: the tests
  check that 1 epoch + save + load + 1 epoch is bit-identical to 2 epochs in a row.
- `model.save_weights(path)` / `model.load_weights(path)`: weights only (for inference or
  for initializing another run).
- Files are written to `path.tmp` and renamed, so a crash never leaves half a checkpoint.

### Serving a trained model

`ml/serve.hpp` puts trained models behind an HTTP API that OpenAI clients understand
(`/v1/models`, `/v1/chat/completions` with streaming, `/v1/completions`). Write a `ServedModel`:

```cpp
class MyModel final : public ml::ServedModel {
    std::string    id() const override { return "my_model"; }  // the "model" of a request
    ml::ChatResult chat(const ml::ChatRequest& r, const ml::EmitText& emit) override {
        // tokenize r.messages, then: ml::sample_token(scores, r.temperature, r.top_p, rng),
        // emit(text of the token) until the end or until emit returns false
    }
};
std::vector<std::unique_ptr<ml::ServedModel>> models;  // any number, chosen by the client
models.push_back(std::make_unique<MyModel>());
ml::ChatServer(std::move(models)).listen("127.0.0.1", 8080);  // does not return
```

`server.add_file("/", "text/html", page)` adds the files of a web page.

Throw `ml::BadRequest` for a question the model cannot take: the client gets status 400 and the
message. The default temperature is 0 (the most likely token), not 1 as at OpenAI.

## 6. Writing a new layer

A single-input layer derives from `ml::Layer`. `Dense` is the full pattern
(`src/layers.cpp`):

```cpp
Dense::Dense(int in, int out, DenseOptions o) : in_(in), out_(out) {
    w_ = &add_param("weight", {in, out}, Init::normal(1/sqrt(in)), o.manifold, /*decay=*/true);
    if (o.bias) b_ = &add_param("bias", {out}, Init::zeros());
}
Shape Dense::output_shape(const Shape& in) const { return {in.rows(), out_}; }

void Dense::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ops::gemm(x, w_->value, y);                       // y = x W
    if (b_) ops::add_row_vector(y, b_->value);        // y += b
    if (ctx.training) x_ = x;                         // backward needs x
}

void Dense::backward(const Tensor& dy, Tensor& dx, Context&) {
    ops::gemm(x_, dy, w_->grad, /*ta=*/true, false, /*acc=*/true);   // dW += x^T dy
    if (b_) ops::col_sums(dy, b_->grad);                              // db += sum_rows dy
    if (dx.defined()) ops::gemm(dy, w_->value, dx, false, /*tb=*/true); // dx = dy W^T
}
```

Steps:

1. **Parameters:** `add_param(name, shape, init, manifold, decay)` in the constructor. The
   name becomes part of the checkpoint key (`<module path>.<name>`).
2. **Kernels:** write the raw-pointer kernel in `include/ml/kernels/cpu.hpp` +
   `src/kernels_cpu.cpp` and its checked wrapper in `ml/ops.hpp` + `src/ops.cpp`.
3. **Forward:** write `y`, and save handles (not copies) to what backward needs when
   `ctx.training`. Saving a workspace tensor is fine: it stays valid until the step ends.
   You can also recompute instead of saving: the choice is yours, per layer.
4. **Backward:** write `dx` if it is defined, **add** into every `param->grad`.
5. **Test:** add a `gradcheck` case to `tests/test_layers.cpp`:

   ```cpp
   ml::MyLayer l(...);
   l.to(ml::Device::cpu(), 11);
   const ml::GradCheck g = ml::gradcheck(l, random({5, 6}, 1));
   CHECK(g.max_rel_error < 5e-3);   // g.worst names the offending tensor
   ```

   With no autograd, gradcheck is the only guard against a wrong backward. Every layer needs
   one. It compares directional derivatives over each whole tensor (along `sign(grad)` and a
   random direction, Richardson-extrapolated central differences): float32 noise stays far
   below the 5e-3 threshold, while a wrong backward shows up at 1e-1 or more.
   `g.entry_rel_error` reports sampled single entries as a diagnostic.

Layers with several inputs (attention with a KV source, a block with a stream and an update)
derive from `ml::Module` directly and define their own `forward` / `backward` signatures.

## 7. Calling kernels directly

Three levels, use the one you need:

| Level | Example | Checks |
| --- | --- | --- |
| Layer | `dense(x, ctx)` | Shapes, saves for backward |
| `ml::ops` | `ml::ops::gemm(a, b, c, ta, tb, acc)` | Shapes, device |
| `ml::cpu` | `ml::cpu::gemm(a_ptr, b_ptr, c_ptr, m, n, k, ta, tb, acc)` | None |

Hot paths (a fused step, an inference loop) can call `ml::cpu::` on raw pointers
(`tensor.f32()`) with no overhead at all. Transposes are flags, so a backward never copies
to transpose.

## 8. nGPT layers

`ml/ngpt.hpp` plus `Embedding` / `SinCosDense` in `ml/layers.hpp` build a normalized
transformer whose activations all stay in [-1, 1]. The full example is
`examples/ngpt_copy/main.cpp` (learns a copy task to 100% in about 2 epochs):

```sh
./build/release/ngpt_copy                                   # examples/ngpt_copy/ngpt_copy.toml
./build/release/ngpt_copy model.layers=4 data.length=16     # overrides
```

| Layer | Computes |
| --- | --- |
| `Embedding(vocab, d)` | I32 ids `[B, T]` to unit rows `[B, T, d]` |
| `SinCosDense(in, out, {groups, rope})` | `z = x W` (unit columns), temperature `t = softplus(g cos_t) + softplus(b)` per group with `cos_t = x w_t` (unit columns) and learned scalars `g`, `b`; output `[r sin(kappa pi z_a), r cos(kappa pi z_a)]` with `r = sqrt(softmax(t z_r))`: unit norm per group. Large `t`: radii close to one-hot; small: uniform. `rope` adds the position phase to the angles |
| `CausalSelfAttention(d, {heads, context})` | q, k, v, o all `SinCosDense` (q, k, v one group per head, q, k with RoPE), scores `tau_h <q, k>` with `tau` learned per head; the concatenated head outputs (norm up to sqrt(H)) are L2-normalized before o |
| `NGPTBlock(d, {ff, attention, update_rate})` | `h = norm(h + s(a_a)(attn(h) - h))`, then the same with a SinCos feed-forward; fused hand-written backward |
| `StreamUpdate(d)` | the nGPT update `norm(h + sigmoid(alpha)(y - h))` (two inputs: a `Module`, not a `Layer`) |
| `Readout(d, vocab)` | cosine logits `scale * h E^T`, `scale` learned |

**Bounds.** With unit inputs every dot product is a cosine in [-1, 1] (`x W`, `x w_t`,
`<q, k>`, `h E^T`) and every activation is a unit vector per group; the only unbounded values
are learned scalars: `kappa`, `g`, `softplus(b)`, `tau`, the readout scale.

**Initialization.** Every temperature on cosine logits starts at the AdaCos scale
`adacos_scale(C) = sqrt(2) ln(C - 1)` for its number of classes C: the pairs per group for the
SinCos radii, the context length for attention `tau` (`AttentionOptions::context`), the vocab
for the readout. No warmup, decay or weight decay: Riemannian Adam on the sphere replaces them.

Losses for sequences: `ops::softmax_xent(logits, target_i32, mask, dlogits)` and
`ops::token_accuracy`; `ops::weighted_xent(logits, target_i32, weight, nll, dlogits)` for policy
gradients, where every token has a weight of its own. Sequence tensors are `[B, T, d]`; every row-wise op sees them as
`[B * T, d]` (the last dim is the feature dim).

## 9. Profiler

```sh
./build/release/ngpt_copy run.profile=true train.epochs=1
```

```cpp
ml::prof::enable();          // off by default: one branch per op when off
model.fit(...);
ml::prof::report();          // stdout
```

Every `ml::ops` call records its time, FLOPs and minimum bytes moved; every layer forward /
backward opens a scope named by its module path (`blocks.0.attn.q [backward]`). The report has:

1. **Machine peaks** of each device used, measured once: CPU (single thread) FMA GFLOP/s, DRAM
   and L2 bandwidth; iGPU FMA GFLOP/s, DRAM and L3 bandwidth (OpenCL event timing); and the
   ridge points (FLOP/byte where a kernel stops being memory bound).
2. **Kernel roofline table, one per device** (GEMMs split by variant: `gemm`, `gemm_tn+=`,
   `gemm_nt`, ...). iGPU times are execution on the GPU from OpenCL events; `launch ms` is the
   host time beyond it (enqueue, waiting). Columns: calls, time, us/call, GFLOP/s, GB/s, arithmetic intensity
   (FLOP/B), **bound** (compute, memory (L2) or memory (DRAM); a call moving under 1 MB is
   judged against L2), **roofline %** (time at the hardware limit / measured time) and
   **save ms** (time left on the table). Sort order = where to work first.
3. **Scope tree**: inclusive and self time per module and phase (`train_step`, `optimizer`,
   `data`, `test_step`), with the top kernels of each scope.

Instrument your own code with `ML_PROF_SCOPE("name")` and
`ML_PROF_KERNEL("name", flops, bytes)` (RAII, free when disabled). Transcendentals count
`prof::kTranscendentalFlops` (10) FLOPs each.

## 10. Errors

Every error is a `std::runtime_error` with the file and line, e.g.
`layers.cpp:24: Dense(6, 4): input [5, 7]` or `config: unknown keys (typo?): train.epcohs`.
Wrap `main` in `try { ... } catch (const std::exception& e)` as the example does.

## Euclidean recurrent models (RMSNorm, SwiGLU, LRU)

For conventional models without the sphere constraints. `RecurrentBlock` (`ml/recurrent.hpp`) has the
same shape and residual stream as `LlamaBlock`, so the two can be swapped or mixed:

```cpp
auto& blocks = add_module<ml::Sequential>("blocks");
blocks.add<ml::RecurrentBlock>(d, ml::RecurrentBlockOptions{.complex = false, .gated = false});  // real LRU
blocks.add<ml::RecurrentBlock>(d, ml::RecurrentBlockOptions{.gated = false});                    // complex LRU
blocks.add<ml::RecurrentBlock>(d, ml::RecurrentBlockOptions{.complex = false});                  // RG-LRU (Griffin)
blocks.add<ml::RecurrentBlock>(d);                                                               // complex, gated
blocks.add<ml::LlamaBlock>(d, ml::LlamaBlockOptions{.heads = 4});                                // attention
```

With gates (the default):

```
n  = RMSNorm(x)
x += out(h * o),  h = LRU(i * in(n), r),  i, o, r = sigmoid(Dense(n))   per-channel gates
x += SwiGLU(RMSNorm(x))
```

- `complex = true` (default): `w` complex channels, stored as `[w real | w imaginary]` per token,
  `a_t = exp(c r_t (-exp(nu) + i theta))`, `h_t = a_t h_{t-1} + sqrt(1 - |a_t|^2) v_t`. Each
  channel decays and rotates; the recurrence gate `r` scales both (r = 0 freezes the channel).
  `theta` starts spread over `[0, max_phase / c]`.
- `complex = false`: Griffin's real RG-LRU (`w` channels, decay only).
- `gated = false`: the plain LRU of Orvieto et al.: no gates, `a = exp(-exp(nu) + i theta)` is the
  same at every token. About 20% faster per step than with gates.
- `ffn = false`: the recurrence only, without the SwiGLU branch (as in `LlamaBlock`).
- A complex state has two numbers per channel: `width = d / 2` gives it the size of a real state of
  width `d`.
- Options: `width` (channels, 0 = d), `ff` (0 = 8 d / 3 rounded up to 32), `c`, `r_min`,
  `r_max`, `max_phase`, `carry` (keep the state across calls for truncated BPTT), `eps`.
- Every weight is Euclidean, so `Adam` with `weight_decay` is plain AdamW here (the decay hits
  the `Dense` weights only; norms, gates' biases, `nu`, `theta` are not decayed).

A full model: `Embedding(vocab, d, Manifold::Euclidean)`, a `Sequential` of `RecurrentBlock`s,
a final `RMSNorm`, and `Dense(d, vocab)` as the head. `examples/induction` builds exactly this
with `model.type=recurrent` (`model.complex=false` for the real state):

```
./build/release/induction model.type=recurrent data.block=8
```

Ops underneath (CPU and iGPU, checked against each other in `test_igpu`): `ops::gated_lru_fwd/bwd`,
`ops::clru_fwd/bwd`, `ops::lru_fwd/bwd`,
`ops::rmsnorm_fwd/bwd`, `ops::swiglu_fwd/bwd`.

## LRU sidecar and sliding window

`AttentionOptions::window` limits attention to the last `window` tokens (0 = whole sequence).
State older than the window can be kept by an optional LRU sidecar on a block
(`BlockOptions::lru`, `LruOptions{.enabled = true}`):

```
a, o2 = attention(x)                    q2: second query heads over the same k, v; o2: own output projection
h1    = normalize(x + ra (a - x))
s_t   = lambda s_{t-1} + sqrt(1 - lambda^2) o2_t      fp32 state, lambda = exp(-exp(nu)) per channel
h2    = normalize(h1 + rl (FFN_l(SinCosDense(s)) - h1))   own 128x128 SinCos read-out and 4x FFN
y     = normalize(h2 + rm (FFN(h2) - h2))
```

- `r_min`, `r_max` (default 0.9, 0.999): initial decays, log-uniform in timescale across channels.
- `carry = true`: the final state of one forward is the initial state of the next (truncated
  BPTT across consecutive chunks of one session, no gradient through the boundary).
  `NGPTBlock::reset_state()` starts a new session.
- The state is not bounded to [-1, 1] (correlated inputs can push it past 1); it stays fp32 and
  the SinCos read-out maps it back to a unit vector before the int8-friendly FFN.
- In `ngpt_arith`: `model.window`, `model.lru_layers` (sidecar on the first N blocks).
