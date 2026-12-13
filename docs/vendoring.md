# Using mllib in another project

mllib is one static library, CMake target `ml::ml`, header `ml/ml.hpp`. The GPU kernels
(OpenCL C and assembly) are embedded in `libml.a`: a built program needs no mllib file at run
time, only the system's `libOpenCL` when the iGPU backend is on.

## 1. Vendored (recommended for experiments)

Put the repository in the project (git submodule or copy), for example in `third_party/mllib`:

```cmake
add_subdirectory(third_party/mllib)
target_link_libraries(my_experiment PRIVATE ml::ml)
```

Once per checkout, for the iGPU backend:

```sh
third_party/mllib/scripts/setup_toolchain.sh   # OpenCL headers + iga64 into mllib/.toolchain
```

Without the toolchain the build prints `iGPU backend OFF, CPU only` and still works on the CPU.
Several checkouts can share one toolchain: `-DML_TOOLCHAIN_DIR=/path/to/.toolchain`.

Examples, tests and install rules are off in this mode. Our warning flags, `-Werror` and
`-march=native` apply to mllib only, not to your code.

## 2. Installed

```sh
cmake -S . -B build/install -G Ninja -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_INSTALL_PREFIX=$HOME/.local
cmake --build build/install --target install
```

```cmake
find_package(mllib 0.1 REQUIRED CONFIG)
target_link_libraries(my_experiment PRIVATE ml::ml)
```

An installed `libml.a` belongs to the machine that built it (`-march=native`, OpenCL path).
Use `-DML_NATIVE=OFF` for other CPUs.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `ML_IGPU` | ON | Build the iGPU backend when the toolchain is found |
| `ML_TOOLCHAIN_DIR` | `mllib/.toolchain` | OpenCL headers and iga64 |
| `ML_NATIVE` | ON | `-march=native` for the library |
| `ML_BUILD_EXAMPLES`, `ML_BUILD_TESTS`, `ML_INSTALL`, `ML_WERROR` | ON only when mllib is the top-level project | |
| `ML_SANITIZE` | empty | For example `address,undefined` (also applied to users of the library) |

Run time: `ML_IGPU_ARENA_MB` (default 1024, at most 4095) sets the GPU memory.

`./check.sh vendor` builds `tests/consumer` both ways and runs it.
