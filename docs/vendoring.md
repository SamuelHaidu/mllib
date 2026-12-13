# Using mllib in another project

mllib is one static library, CMake target `ml::ml`, header `ml/ml.hpp`. The GPU kernels
(OpenCL C and assembly) are embedded in `libml.a`: a built program needs no mllib file at run
time, only the system's OpenCL library when the iGPU backend is on.

## 1. Vendored (recommended for experiments)

Put the repository in the project (git submodule or copy), for example in `third_party/mllib`:

```cmake
add_subdirectory(third_party/mllib)
target_link_libraries(my_experiment PRIVATE ml::ml)
```

Examples, tests and install rules are off in this mode. Our warning flags, `-Werror` and
`-march=native` apply to mllib only, not to your code.

## 2. Installed

```sh
cmake -S . -B build/install -G Ninja -DCMAKE_INSTALL_PREFIX=$HOME/.local
cmake --build build/install --target install
```

```cmake
find_package(mllib 0.1 REQUIRED CONFIG)
target_link_libraries(my_experiment PRIVATE ml::ml)
```

An installed `libml.a` belongs to the machine that built it (`-march=native`, OpenCL path).
Use `-DML_NATIVE=OFF` for other CPUs.

## iGPU toolchain

Once per checkout. The build looks for three things in `mllib/.toolchain`, then in the system:

| Needed | Where in `.toolchain` |
| --- | --- |
| `iga64`, Intel's Xe assembler | `bin/` (or on `PATH`) |
| OpenCL headers (`CL/cl.h`) | `include/` |
| OpenCL library to link (`OpenCL.lib` on Windows) | `lib/` |

On Ubuntu, `scripts/setup_toolchain.sh` downloads the first two (the library comes with the
OpenCL runtime). On Windows, put the files there by hand.

Without them the build prints `iGPU backend OFF, CPU only` and still works on the CPU. Several
checkouts can share one toolchain: `-DML_TOOLCHAIN_DIR=/path/to/.toolchain`.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `ML_IGPU` | ON | Build the iGPU backend when the toolchain is found |
| `ML_TOOLCHAIN_DIR` | `mllib/.toolchain` | OpenCL headers and iga64 |
| `ML_NATIVE` | ON | `-march=native` for the library |
| `ML_BUILD_EXAMPLES`, `ML_BUILD_TESTS`, `ML_INSTALL`, `ML_WERROR` | ON only when mllib is the top-level project | |
| `ML_SANITIZE` | empty | For example `address,undefined` (also applied to users of the library) |

Run time: `ML_IGPU_ARENA_MB` (default 1024, at most 4095) sets the GPU memory.

The `consumer_*` tests (`cmake --workflow --preset check`) build `tests/consumer` both ways and run
it.
