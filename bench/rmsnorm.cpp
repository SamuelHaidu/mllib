// Microbenchmark: RMSNorm alone, forward and backward, at the shapes of examples/llama. Takes about
// a second. Compare with bench/rmsnorm_torch.py.
//
//   ./build/release/bench_rmsnorm [rows d]     # default 8192 256

#include <algorithm>
#include <cstdio>
#include <exception>

#include "common.hpp"

namespace {

struct Norm {
    ml::Tensor x, w, dy;        // inputs
    ml::Tensor y, inv, dx, dw;  // outputs

    Norm(int m, int n, ml::Device device) {
        x   = bench::random({m, n}, 1).to(device);
        w   = bench::random({n}, 2).to(device);
        dy  = bench::random({m, n}, 3).to(device);
        y   = ml::Tensor::zeros({m, n}, ml::DType::F32, device);
        inv = ml::Tensor::zeros({m}, ml::DType::F32, device);
        dx  = ml::Tensor::zeros({m, n}, ml::DType::F32, device);
        dw  = ml::Tensor::zeros({n}, ml::DType::F32, device);
    }
    void forward() { ml::ops::rmsnorm_fwd(x, w, y, inv, 1e-5F); }
    void backward() { ml::ops::rmsnorm_bwd(x, w, inv, dy, dx, dw); }
};

}  // namespace

int main(int argc, char** argv) try {
    const int m = bench::arg(argc, argv, 1, 8192);
    const int n = bench::arg(argc, argv, 2, 256);

    Norm gpu(m, n, ml::Device::igpu()), cpu(m, n, ml::Device::cpu());
    for (Norm* x : {&gpu, &cpu}) {
        x->forward();
        x->backward();
    }
    const double err = std::max(
        {bench::error(gpu.y, cpu.y), bench::error(gpu.dx, cpu.dx), bench::error(gpu.dw, cpu.dw)}
    );
    const double fwd = bench::median_ms(gpu.y, [&] { gpu.forward(); });
    const double bwd = bench::median_ms(gpu.y, [&] { gpu.backward(); });
    std::printf(
        "mllib RMSNorm %dx%d: forward %.3f ms  backward %.3f ms  total %.3f ms  error %.1e %s\n",
        m,
        n,
        fwd,
        bwd,
        fwd + bwd,
        err,
        err < 1e-4 ? "ok" : "WRONG"
    );
    return err < 1e-4 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
