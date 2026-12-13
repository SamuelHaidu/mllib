# mllib

A lean C++20 training library: Keras-style Model / fit / logs / checkpoints around
hand-written layers. No autograd, no graph, no per-op dispatch overhead: every layer owns
its forward and backward, and every kernel is a plain function you can call directly.

```sh
./scripts/setup_toolchain.sh   # once, for the iGPU backend (skip it for CPU only)
./check.sh                  # format, build, tests, ASan/UBSan tests, use from another project
./build/release/logreg      # smoke test: logistic regression end to end
./build/release/logreg train.epochs=20 train.lr=3e-3   # overrides; same run.dir resumes
```

## Use it in a project

```cmake
add_subdirectory(third_party/mllib)
target_link_libraries(my_experiment PRIVATE ml::ml)
```

Details, options and `find_package`: [docs/vendoring.md](docs/vendoring.md).

## Documentation
- [docs/vendoring.md](docs/vendoring.md): how to use mllib from another project.
- [docs/guide.md](docs/guide.md): how to use it: config, data, writing a model, fit,
  optimizer and schedules, runs and checkpoints, writing a layer, calling kernels directly.
- [docs/reference.md](docs/reference.md): every class and function available today, with a
  status table of what exists and what does not yet.

## At a glance
| Level | Where | What |
| --- | --- | --- |
| kernels | `ml/kernels/cpu.hpp` | Raw-pointer functions, no checks |
| ops | `ml/ops.hpp` | Same ops on Tensors: shape checks + device dispatch |
| layers | `ml/layers.hpp`, `ml/llama.hpp`, `ml/recurrent.hpp`, `ml/moe.hpp`, `ml/ngpt.hpp` | `Dense`, `Embedding`, `RMSNorm`, `SwiGLU`, `LlamaBlock`, gated LRU blocks, top-1 router, nGPT (unit sphere) blocks: forward + hand-written backward |
| model | `ml/model.hpp` | Subclass `Model`, write the steps; get fit / evaluate / callbacks / checkpoints |
| run | `ml/config.hpp`, `ml/run.hpp` | Config file + `key=value` overrides, run directory with resume |

Checkpoints are safetensors (weights + Adam moments + metadata), readable from PyTorch, JAX
or numpy.

Profiler: `ml::prof::enable()` + `ml::prof::report()` (or `run.profile=true` in the
examples) prints a per-kernel roofline (compute / memory bound, % of the hardware limit) and
a per-module time tree.

```sh
./build/release/ngpt_copy                        # nGPT learns to copy a sequence (~1 min)
./build/release/ngpt_copy run.profile=true train.epochs=1
```

Devices: `cpu`, or `igpu` (Intel Iris Xe: OpenCL + the hand-written Xe-LP assembly GEMMs,
zero-copy shared memory), chosen at `compile({.device = ...})` or `run.device=igpu` in the
examples. Built when the toolchain is present (`scripts/setup_toolchain.sh`); `test_igpu`
checks every op against the CPU.

## Limits today
- The iGPU backend is for Intel Xe-LP (Iris Xe) only, with at most 4 GB of GPU memory.
- The CPU backend is a plain reference implementation (correct, not fast).
- Attention has a fast iGPU kernel for `tokens x head size <= 1536`; longer sequences are slow.
- F32 only: no F16 or int8.
