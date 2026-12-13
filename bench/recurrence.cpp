// Microbenchmark: the gated LRU alone (ops::gated_lru), forward and backward. Takes about a second.
// Try few long sequences: they run split into blocks of tokens (time_blocks in src/igpu).
//
//   ./build/release/bench_recurrence [B T state complex]     # default 32 256 256 1
//
// The error is the largest difference from the CPU kernels relative to the largest entry.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "common.hpp"

namespace {

struct Recurrence {
    ml::ops::GatedLru      x;
    ml::Tensor             dz, h, last, z;
    ml::ops::GatedLruGrads grad;

    Recurrence(int B, int T, int state, bool cplx, ml::Device device) {
        const int       d = cplx ? state / 2 : state;  // a complex channel has two numbers
        const ml::Shape wide{B, T, state}, narrow{B, T, d};
        std::uint64_t   seed  = 0;
        const auto      input = [&](const ml::Shape& s, float scale = 1, float shift = 0) {
            ml::Tensor t = bench::random(s, ++seed);
            for (std::int64_t i = 0; i < t.numel(); ++i) {
                t.f32()[i] = (t.f32()[i] * scale) + shift;
            }
            return t.to(device);
        };
        const auto output = [&](const ml::Shape& s) {
            return ml::Tensor::zeros(s, ml::DType::F32, device);
        };
        x.u  = input(wide);
        x.i  = input(wide);
        x.r  = input(narrow);
        x.o  = input(wide);
        x.bi = input({state});
        x.br = input({d});
        x.bo = input({state});
        x.nu = input({d}, 0.3F, -6);
        x.h0 = input({B, state});
        dz   = input(wide);
        h    = output(wide);
        last = output({B, state});
        z    = output(wide);
        grad = {
            output(wide),
            output(wide),
            output(narrow),
            output(wide),
            output({state}),
            output({d}),
            output({state}),
            output({d}),
            {}
        };
        if (cplx) {
            x.theta    = input({d}, 0.1F, 0.2F);
            grad.theta = output({d});
        }
    }
    void forward() { ml::ops::gated_lru_fwd(x, h, last, z); }
    void backward() { ml::ops::gated_lru_bwd(x, h, dz, grad); }
};

}  // namespace

int main(int argc, char** argv) try {
    const int  B     = bench::arg(argc, argv, 1, 32);
    const int  T     = bench::arg(argc, argv, 2, 256);
    const int  state = bench::arg(argc, argv, 3, 256);
    const bool cplx  = bench::arg(argc, argv, 4, 1) != 0;

    Recurrence gpu(B, T, state, cplx, ml::Device::igpu()),
        cpu(B, T, state, cplx, ml::Device::cpu());
    for (Recurrence* r : {&gpu, &cpu}) {
        r->forward();
        r->backward();
    }
    double err = 0;
    for (const auto& [a, b] :
         {std::pair{&gpu.z, &cpu.z},
          {&gpu.last, &cpu.last},
          {&gpu.grad.u, &cpu.grad.u},
          {&gpu.grad.i, &cpu.grad.i},
          {&gpu.grad.r, &cpu.grad.r},
          {&gpu.grad.o, &cpu.grad.o},
          {&gpu.grad.nu, &cpu.grad.nu},
          {&gpu.grad.bi, &cpu.grad.bi}}) {
        err = std::max(err, bench::error(*a, *b));
    }
    const double fwd = bench::median_ms(gpu.h, [&] { gpu.forward(); });
    const double bwd = bench::median_ms(gpu.h, [&] { gpu.backward(); });
    std::printf(
        "mllib gated LRU %dx%d, %s state of %d: forward %.2f ms  backward %.2f ms  total %.2f ms  "
        "error %.1e %s\n",
        B,
        T,
        cplx ? "complex" : "real",
        state,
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
