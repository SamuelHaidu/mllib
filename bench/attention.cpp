// Microbenchmark: causal attention alone, forward and backward, at the shapes of examples/llama.
// Takes about a second. Compare with bench/attention_torch.py.
//
//   ./build/release/bench_attention [B T H dh]     # default 32 256 4 64
//
// The error is the largest difference from the CPU kernels relative to the largest entry, on a
// batch of 2: a fast wrong kernel is worth nothing.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include "common.hpp"

namespace {

struct Attention {
    ml::Tensor q, k, v, scale, d_o;            // inputs
    ml::Tensor o, probs, dq, dk, dv, d_scale;  // outputs

    Attention(int B, int T, int H, int dh, ml::Device device) {
        std::uint64_t seed  = 0;
        const auto    input = [&](const ml::Shape& s) {
            return bench::random(s, ++seed).to(device);
        };
        const auto output = [&](const ml::Shape& s) {
            return ml::Tensor::zeros(s, ml::DType::F32, device);
        };
        const ml::Shape x{B, T, H * dh};
        q     = input(x);
        k     = input(x);
        v     = input(x);
        d_o   = input(x);
        scale = ml::Tensor::from(
                    std::vector<float>(
                        static_cast<std::size_t>(H), 1.0F / std::sqrt(static_cast<float>(dh))
                    ),
                    {H}
        )
                    .to(device);
        o       = output(x);
        probs   = output(ml::ops::attention_probs_shape(x, H));
        dq      = output(x);
        dk      = output(x);
        dv      = output(x);
        d_scale = output({H});
    }
    void forward() { ml::ops::attention_fwd(q, k, v, scale, o, probs); }
    void backward() { ml::ops::attention_bwd(q, k, v, scale, probs, d_o, dq, dk, dv, d_scale); }
};

}  // namespace

int main(int argc, char** argv) try {
    const int B  = bench::arg(argc, argv, 1, 32);
    const int T  = bench::arg(argc, argv, 2, 256);
    const int H  = bench::arg(argc, argv, 3, 4);
    const int dh = bench::arg(argc, argv, 4, 64);

    Attention    a(B, T, H, dh, ml::Device::igpu());
    const double fwd = bench::median_ms(a.o, [&] { a.forward(); });
    const double bwd = bench::median_ms(a.o, [&] { a.backward(); });

    Attention gpu(2, T, H, dh, ml::Device::igpu()), cpu(2, T, H, dh, ml::Device::cpu());
    for (Attention* x : {&gpu, &cpu}) {
        x->forward();
        x->backward();
    }
    const double err = std::max(
        {bench::error(gpu.o, cpu.o),
         bench::error(gpu.dq, cpu.dq),
         bench::error(gpu.dk, cpu.dk),
         bench::error(gpu.dv, cpu.dv),
         bench::error(gpu.d_scale, cpu.d_scale)}
    );
    std::printf(
        "mllib attention %dx%dx%dx%d: forward %.2f ms  backward %.2f ms  total %.2f ms  error %.1e "
        "%s\n",
        B,
        T,
        H,
        dh,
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
