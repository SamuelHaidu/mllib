# mllib reference (current resources)

Everything that exists today, by header. All names are in namespace `ml`. Status as of
2026-12-13: fp32 only.

## Status

| Area | Available | Not yet |
| --- | --- | --- |
| Devices | CPU, iGPU (Intel Iris Xe: OpenCL + Xe-LP assembly GEMMs, zero-copy arena) | Multiple GPUs |
| Precision | F32 | F16 storage, Int8 |
| Kernels | CPU: plain C++ loops. iGPU: assembly GEMMs (aligned shapes), OpenCL C for the rest (`kernels/ml.cl`) | Blocked / oneDNN CPU GEMM, VNNI int8, flash attention (the scores are stored, O(T^2) memory) |
| Layers | `Dense`, `Sigmoid`, `GELU`, `Sequential`, `Embedding`, `RMSNorm`, `SwiGLU`, `LlamaBlock` (RoPE, window, KV-cache `begin_decode` / `step`), `RecurrentBlock`, `ComplexGateLRU`, `TopOneMoE`; unit sphere: `SinCosDense`, `SphereSwiGLU`, `SphereGELU`, `CausalSelfAttention`, `StreamUpdate`, `NGPTBlock`, `Readout`; experimental: `PairRecurrentBlock`, `LRUBlock`, `RGLRUBlock` | KV cache for the nGPT blocks, routers with more than 2 experts |
| Losses | Binary cross-entropy, softmax cross-entropy (I32 targets, mask) | KL, MSE |
| Optimizer | Adam / AdamW, Riemannian on the sphere, Muon (`AdamConfig::muon`), global clip | - |
| Schedules | Constant, cosine with warmup and restarts, hold then decay (`StableDecay`) | - |
| Data | `Dataset` interface, `ArrayDataset` | File-backed datasets |
| Training | `Model` with fit / evaluate / predict, callbacks | Early-stopping callback (possible today through `stop_training`) |
| I/O | safetensors save / load, full state and weights only | - |
| Serving | `ChatServer`: HTTP with the OpenAI API, streaming, several models | Batched requests, tools, log probabilities |
| Tooling | Config, run directories, `gradcheck`, profiler (roofline + scope tree), CMake presets | Lint stage not yet run clean |

## Headers

| Header | Contents |
| --- | --- |
| `ml/ml.hpp` | Includes everything below |
| `ml/base.hpp` | Errors, dtypes, devices, clock, RNG |
| `ml/tensor.hpp` | `Shape`, `Storage`, `Tensor`, `Workspace` |
| `ml/kernels/cpu.hpp` | Raw-pointer CPU kernels (`ml::cpu`) |
| `ml/ops.hpp` | Tensor ops (`ml::ops`) |
| `ml/module.hpp` | `Parameter`, `Init`, `Manifold`, `Context`, `Module`, `Layer` |
| `ml/layers.hpp` | `Dense`, `Sigmoid`, `Embedding`, `SinCosDense`, `RMSNorm`, `SwiGLU`, `Sequential`, `adacos_scale` |
| `ml/llama.hpp` | `LlamaBlock` (`LlamaBlockOptions`): pre-norm RMSNorm, RoPE attention, SwiGLU, optional dropout on the feed-forward output (`ffn_dropout`, training only); decoding with a KV cache |
| `ml/moe.hpp` | `TopOneMoE` (`MoEOptions`): top-1 router between a SwiGLU and a residual block, with balancing |
| `ml/recurrent.hpp` | `ComplexGateLRU`, `PairRecurrentBlock`, `RecurrentBlock` (`RecurrentBlockOptions`): Euclidean pre-norm residual block, complex or real gated LRU + SwiGLU |
| `ml/ngpt.hpp` | `StreamUpdate`, `CausalSelfAttention` (`AttentionOptions`: `window`, `second_query`), `NGPTBlock` (`LruOptions` sidecar), `Readout` |
| `ml/profile.hpp` | `prof::enable`, `prof::report`, `prof::machine`, `ML_PROF_SCOPE`, `ML_PROF_KERNEL` |
| `ml/optim.hpp` | `Adam`, `AdamConfig`, `LrSchedule`, `ConstantLr`, `CosineRestarts`, `StableDecay` |
| `ml/data.hpp` | `Batch`, `Dataset`, `ArrayDataset` |
| `ml/callbacks.hpp` | `Logs`, `Callback`, `ProgressBar`, `CsvLogger`, `ModelCheckpoint` |
| `ml/json.hpp` | `Json`: parse, read, write |
| `ml/serve.hpp` | `ServedModel`, `ChatServer`, `sample_token`, `BadRequest` |
| `ml/model.hpp` | `Model`, `CompileOptions`, `FitOptions`, `History`, `gradcheck` |
| `ml/io.hpp` | `TensorFile`, `save_safetensors`, `load_safetensors` |
| `ml/config.hpp` | `Config` |
| `ml/run.hpp` | `Run` |

## base.hpp

| Name | Description |
| --- | --- |
| `fail(msg)` | Throws `std::runtime_error` |
| `ML_CHECK(cond, msg)` | Fails with `file:line: msg` when `cond` is false |
| `DType` | `F32, F16, I32, I8, U8`; `dtype_size`, `dtype_name` (safetensors names), `dtype_from_name` |
| `Device` | `Device::cpu()`, `Device::igpu(i)`; `device_name(d)` |
| `device_memory_used(d)` | Bytes of iGPU memory in use (0 for the CPU) |
| `device_memory_peak(d)`, `reset_device_memory_peak(d)` | The most `device_memory_used` has been since the start or the reset, as torch's `max_memory_allocated`: what `ML_IGPU_ARENA_MB` must hold |
| `monotonic_seconds()` | Clock for measuring durations |
| `Rng(seed)` | xoshiro256**: `next()`, `below(n)`, `uniform()` in [0, 1), `normal()` |

## tensor.hpp

**`Shape`**: up to 4 dims, row-major. `Shape{n, d}`, `rank()`, `operator[]`, `numel()`,
`rows()` (first dim), `cols()` (numel / rows, the matrix view kernels use), `str()`.

**`Tensor`**: a view (shape + dtype + offset) on a shared, 64-byte-aligned `Storage`.
Copying a Tensor copies the handle, never the data.

| Member | Description |
| --- | --- |
| `Tensor::empty(shape, dtype, device)` | Uninitialized |
| `Tensor::zeros(shape, dtype, device)` | Zero-filled |
| `Tensor::from(span<const float>, shape)` | CPU F32 copy of host values |
| `defined()`, `shape()`, `dtype()`, `device()`, `numel()`, `rows()`, `cols()`, `bytes()` | Info |
| `f32()`, `i32()`, `raw()` | Host pointers, CPU only (checked) |
| `view(shape)` | Same data, new shape (same numel) |
| `slice_rows(begin, end)` | View of rows `[begin, end)` |
| `clone()` | Deep copy |
| `to_vector()` | F32 to `std::vector<float>` |

**`Workspace`**: per-step bump allocator. `take(shape, dtype)`, `zeros(shape, dtype)`,
`reset()`, `peak()`. Grows in blocks during the first step; `reset()` then takes the same
blocks again from the first, giving the ends no take reached back to the arena (they become one
block of peak size when no tensor uses them any more). `mark()` / `rewind(mark)` give back
everything taken since the mark, for temporaries nothing reads afterwards (a layer's backward:
`Sequential` rewinds after each layer).

## kernels/cpu.hpp (`ml::cpu`)

Raw pointers, row-major, no checks. `acc` = add into the output.

| Kernel | Computes |
| --- | --- |
| `gemm(a, b, c, m, n, k, ta, tb, acc)` | `c (+)= op(a) op(b)`, transposes as flags |
| `add_row_vector(y, v, m, n)` | `y[i, :] += v` |
| `mul_row_vector(y, v, m, n)` | `y[i, :] *= v` |
| `col_dots(a, b, out, m, n)` | `out += sum_i a[i, :] b[i, :]` (gradients of per-column gains) |
| `normalize_rows_fwd` / `normalize_rows_bwd` | Rows to unit L2 norm, and `dx = (dy - y <y, dy>) / |x|` |
| `col_sums(x, out, m, n)` | `out += sum_i x[i, :]` |
| `sigmoid_fwd(x, y, n)` / `sigmoid_bwd(y, dy, dx, n)` | Sigmoid and `dx = dy y (1 - y)` |
| `bce(p, t, mask, dp, n, weight)` | Mean binary cross-entropy over masked rows, writes `dp`; returns the mean |
| `binary_accuracy(p, t, mask, n)` | Share of rows where `p >= 0.5` matches `t >= 0.5` |
| `sphere_normalize(w, rows, cols, by_cols)` | Unit-norm rows or columns |
| `sphere_project(w, g, rows, cols, by_cols)` | `g -= w <w, g>` (tangent projection) |
| `adam_step(w, g, m, v, n, AdamArgs)` | One Adam / AdamW update |
| `sum_squares`, `scale`, `fill`, `axpy`, `dot` | Utilities |
| `softplus_fwd` / `softplus_bwd` | `log(1 + e^u)` and `dy sigmoid(u)` |
| `sincos_fwd` / `sincos_bwd` | SinCos activation with per-row temperature and optional RoPE phase; backward from y (no sin / cos recomputed) |
| `stream_update_fwd` / `stream_update_bwd` | `normalize(h + sigmoid(alpha)(y - h))` |
| `attention_fwd` / `attention_bwd` | Causal attention `[B, T, H dh]`. `probs` is allocated by the caller with `attention_probs_shape`, and only `attention_bwd` reads it. `window > 0`: banded, memory and work O(T window) (tiled iGPU kernels) |
| `gated_lru_fwd` / `gated_lru_bwd` | LRU with input, recurrence and output gates in one pass; real state, or complex with `theta` |
| `clru_fwd` / `clru_bwd` | Complex diagonal LRU, `lambda = exp(-exp(nu) + i theta)` per channel |
| `lru_fwd` / `lru_bwd` | Real diagonal LRU `h_t = lambda h_{t-1} + sqrt(1 - lambda^2) x_t`, `lambda = exp(-exp(nu))` per channel, initial state `[B, d]`, returns the last state |
| `embedding_fwd` / `embedding_bwd` | Row gather / scatter-add |
| `softmax_xent`, `token_accuracy` | Masked cross-entropy over integer targets |
| `weighted_xent` | Cross-entropy with a weight of any sign per row, and `-log p` of every row: the loss of policy gradients |

## ops.hpp (`ml::ops`)

Same operations on Tensors, with shape and device checks, each recorded by the profiler
(time, FLOPs, bytes): every kernel above, plus `copy`. Matrix view: `[..., n]` is
`[outer, inner]` with inner = the last dim (`Shape::inner()` / `outer()`), so `[B, T, d]`
is `[B * T, d]`. Outputs are preallocated by the caller.

## module.hpp

| Name | Description |
| --- | --- |
| `Manifold` | `Euclidean`, `SphereRows` (unit rows: embeddings), `SphereCols` (unit columns: projections) |
| `Init` | `Init::zeros()`, `constant(v)`, `normal(std)`, `sphere()` (random unit rows / columns) |
| `Parameter` | `name` (full dotted path), `shape`, `init`, `manifold`, `trainable`, `decay`, `value`, `grad` |
| `Context` | `ws` (step workspace), `training` |
| `Module` | `parameters()` (recursive, full names), `num_parameters()`, `to(device, seed)` (allocate + init), `zero_grad()`, `summary()`; protected `add_param(...)`, `add_module<M>(name, args...)` |
| `Layer` | Single-input module: `output_shape(in)`, `forward(x, y, ctx)`, `backward(dy, dx, ctx)`, and `layer(x, ctx)` which allocates `y` from the workspace |

## layers.hpp

| Layer | Parameters | Notes |
| --- | --- | --- |
| `Dense(in, out, DenseOptions)` | `weight [in, out]`, `bias [out]` | Options: `bias` (default true), `manifold` (`SphereCols` for nGPT-style projections, init on the sphere, no decay), `init_std` (default `1/sqrt(in)`). Saves `x` |
| `Sigmoid` | none | Saves `y` |
| `Embedding(vocab, d, manifold)` | `weight [vocab, d]` | `SphereRows` (default, nGPT) or `Euclidean` (init N(0, 1)) |
| `RMSNorm(d, eps = 1e-6)` | `weight [d]` (init 1, no decay) | `y = x w / sqrt(mean(x^2) + eps)`. Saves `x`, `inv` |
| `SwiGLU(d, ff)` | `gate_up.weight [d, 2 ff]`, `down.weight [ff, d]` | `down(silu(gate x) * up x)`, no biases; gate and up are one GEMM. Saves the packed `[gate \| up]` |
| `Sequential` | its children's | `add<M>(args...)`; children named `0`, `1`, ...; saves every input |

## optim.hpp

| Name | Description |
| --- | --- |
| `ConstantLr(lr)` | Fixed rate |
| `CosineRestarts(CosineRestartsConfig)` | `peak_lr`, `min_lr`, `warmup`, `cycle`, `cycle_mult`, `peak_decay` |
| `AdamConfig` | `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, `weight_decay = 0` (AdamW, only `decay` params), `clip_norm = 0` (off) |
| `Adam(schedule or lr, config)` | `bind(params)`, `step()` (clip, update, zero grads; returns the gradient norm), `lr()`, `steps()`, `set_steps()`, `m()`, `v()`, `params()` |

Sphere parameters: tangent projection, Adam step, renormalization; no weight decay.

## data.hpp

| Name | Description |
| --- | --- |
| `Batch` | `set(name, t)` (chainable), `get(name)` (fails listing available names), `find(name)`, `rows()`, `items()` |
| `Dataset` | Interface: `steps_per_epoch()`, `next()`, `on_epoch_end()` |
| `ArrayDataset(arrays, batch, shuffle, seed)` | In-memory; shuffles per epoch; drops the last partial batch; reuses buffers; `size()` |

## callbacks.hpp

| Name | Description |
| --- | --- |
| `Logs` | Ordered `(name, value)`: `set`, `get(name, fallback)`, `has`, `items` |
| `Callback` | Hooks: `on_train_begin`, `on_epoch_begin`, `on_batch_end` (running means + `lr`), `on_epoch_end` (epoch means, `val_*`, `time`), `on_train_end` |
| `ProgressBar(width = 30)` | Keras-style line; redrawn in place on a terminal at most 10 times/s, one line per epoch otherwise |
| `CsvLogger(path)` | One row per epoch; appends on resume |
| `ModelCheckpoint(dir, every = 1, keep = 3, subdir = "checkpoints")` | `{dir}/{subdir}/epoch_N.safetensors` (last `keep`) and `{dir}/last.safetensors` (resume point) |

## model.hpp

| Name | Description |
| --- | --- |
| `Model(name)` | Subclass; override `train_step` (required), `test_step`, `predict_step` |
| `CompileOptions` | `device` (CPU), `optimizer` (required to train), `seed` |
| `FitOptions` | `epochs` (total), `steps_per_epoch` (0 = dataset's), `callbacks` (empty = progress bar), `validation`, `validation_steps` |
| `compile(opts)` | Allocates and initializes parameters, binds the optimizer |
| `fit(train, opts)` | Returns `History` (epoch logs) |
| `evaluate(data, steps)` | Mean of `test_step` logs |
| `train_on_batch`, `test_on_batch`, `predict_on_batch` | One step; `train_on_batch` adds `lr` and `grad_norm` |
| `save` / `load` | Full state: weights, Adam moments, step, epoch |
| `save_weights` / `load_weights` | Weights only |
| `optimizer()`, `device()`, `epoch()`, `step()`, `stop_training` | State |
| `gradcheck(layer, x, samples = 64, eps = 1e-2)` | Finite-difference check of `dx` (skipped for integer inputs) and every parameter gradient: `max_rel_error` / `worst` (directional, pass criterion), `entry_rel_error` / `entry_worst` (sampled entries, diagnostic) |

## io.hpp

`TensorFile{tensors, metadata}` with `find(name)` and `meta(key)`;
`save_safetensors(path, file)` (atomic: write `.tmp`, rename);
`load_safetensors(path)` (tensors on CPU).

## config.hpp

`Config::parse(text)`, `Config::load(path)`, `Config::from_args(argc, argv, default_file)`,
`set`, `has`, `get<T>(key)`, `get<T>(key, fallback)` for `std::string`, `int`,
`std::int64_t`, `float`, `double`, `bool`; `dump()`; `check_unused()`.

## run.hpp

`Run(dir, cfg)` writes `config.toml` (or `config.resumed.toml` if it exists). `path(file)`,
`resuming()`, `resume(model)` (loads `last.safetensors` if present, prints where it
resumed), `callbacks(checkpoint_every = 1)` (progress bar + `log.csv` + checkpoints).

## Tests

| Test | Covers |
| --- | --- |
| `test_core` | Tensors and views, workspace reuse, GEMM with every transpose combination, config parsing and typo detection, schedules, Adam on the sphere keeping unit norm |
| `test_layers` | `gradcheck` of `Dense`, sphere `Dense`, `Sigmoid`, `Sequential`, `Embedding`, `SinCosDense` (with and without RoPE), `CausalSelfAttention` (also windowed), `NGPTBlock` (also with window + LRU sidecar), `Readout` (directional errors at most 4.6e-3, threshold 5e-3); window isolation; LRU chunked = full |
| `test_igpu` | Every iGPU op against the CPU |
| `tests/consumer` | A separate project that uses mllib vendored and installed (`cmake --workflow --preset check`) |
| `test_model` | Logistic regression learns (train and validation accuracy above 0.9), safetensors round trip, bit-identical resume |

## Repository layout

```
mllib/
  CMakeLists.txt  CMakePresets.json  README.md  AGENTS.md
  cmake/          embed.cmake (kernels -> C++), package config for find_package
  docs/           guide.md (how to use), vendoring.md (from another project), reference.md
  include/ml/     public headers
  src/            implementation, one .cpp per header; src/igpu/ the GPU backend
  kernels/        OpenCL C kernels
  tools/isagen    generator of the assembly GEMMs
  scripts/        setup_toolchain.sh
  examples/       logreg (smoke test), induction, ngpt_copy, ngpt_arith (benchmark of opt/),
                  llama (reference model, with a PyTorch comparison)
  bench/          microbenchmarks of single kernels, most with the same in PyTorch
  tests/          one executable per area, consumer/ (a project that uses the library)
  opt/            kernel optimization search: tool, plan, history
```
