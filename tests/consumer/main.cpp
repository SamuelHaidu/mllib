// Uses only the public header. Compares one GEMM and one layer on the CPU and, when present,
// the iGPU (which proves that the GPU kernels come from the library, not from a path).
#include <cmath>
#include <cstdio>

#include "ml/ml.hpp"

int main() {
    int unused   = (int)3.7;  // must compile: mllib's -Werror / warning flags do not reach users
    const int  n = 64;
    ml::Rng    rng(1);
    ml::Tensor a = ml::Tensor::empty({n, n}), b = ml::Tensor::empty({n, n});
    for (int i = 0; i < n * n; ++i) {
        a.f32()[i] = (float)rng.normal();
        b.f32()[i] = (float)rng.normal();
    }
    ml::Tensor c = ml::Tensor::zeros({n, n});
    ml::ops::gemm(a, b, c);

    ml::Dense     layer(n, 8);
    ml::Workspace ws;
    ml::Context   ctx{&ws, false};
    layer.to(ml::Device::cpu(), 1);
    if (!(layer(a, ctx).shape() == ml::Shape{n, 8})) {
        return 1;
    }
    if (!ml::device_available(ml::Device::igpu())) {
        std::printf("ok: cpu\n");
        return 0;
    }
    const ml::Device gpu = ml::Device::igpu();
    ml::Tensor       g   = ml::Tensor::zeros({n, n}, ml::DType::F32, gpu);
    ml::ops::gemm(a.to(gpu), b.to(gpu), g);
    const auto want = c.to_vector(), got = g.to_vector();
    double     worst = 0, norm = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double d = std::fabs((double)want[i] - got[i]);
        if (!(d < 1e-3)) {  // also catches NaN
            std::printf("FAILED: c[%zu] cpu %g igpu %g\n", i, want[i], got[i]);
            return 1;
        }
        worst = std::fmax(worst, d);
        norm += (double)got[i] * got[i];
    }
    const double rms = std::sqrt(norm / (double)got.size());  // about sqrt(n) = 8
    std::printf(
        "%s: cpu + igpu, max difference %.1e, rms %.2f\n", rms > 4 ? "ok" : "FAILED", worst, rms
    );
    return rms > 4 ? 0 : 1;
}
