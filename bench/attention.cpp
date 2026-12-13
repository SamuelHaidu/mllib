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
#include <cstdlib>
#include <exception>
#include <vector>

#include "ml/ml.hpp"

namespace {

struct Attention {
    ml::Tensor q, k, v, scale, d_o;            // inputs
    ml::Tensor o, probs, dq, dk, dv, d_scale;  // outputs

    Attention(int B, int T, int H, int dh, ml::Device device) {
        ml::Rng    rng(1);
        const auto input = [&](const ml::Shape& s) {
            ml::Tensor x = ml::Tensor::empty(s);
            for (std::int64_t i = 0; i < x.numel(); ++i) {
                x.f32()[i] = static_cast<float>(rng.normal());
            }
            return x.to(device);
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
        probs   = output({B, H, T, T});
        dq      = output(x);
        dk      = output(x);
        dv      = output(x);
        d_scale = output({H});
    }
    void forward() { ml::ops::attention_fwd(q, k, v, scale, o, probs); }
    void backward() { ml::ops::attention_bwd(q, k, v, scale, probs, d_o, dq, dk, dv, d_scale); }
    void wait() { (void)o.raw(); }
};

template <class F>
double median_ms(Attention& a, F run) {
    std::vector<double> ms;
    for (int i = 0; i < 12; ++i) {
        a.wait();
        const double t0 = ml::monotonic_seconds();
        run();
        a.wait();
        if (i >= 2) {  // the first calls compile the kernels
            ms.push_back(1e3 * (ml::monotonic_seconds() - t0));
        }
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

double error(const ml::Tensor& got, const ml::Tensor& want) {
    const std::vector<float> a = got.to_vector(), b = want.to_vector();
    double                   diff = 0, top = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(static_cast<double>(a[i]) - b[i]));
        top  = std::max(top, std::fabs(static_cast<double>(b[i])));
    }
    return std::isfinite(diff) ? diff / top : INFINITY;
}

}  // namespace

int main(int argc, char** argv) try {
    const auto arg = [&](int i, int fallback) {
        return argc > i ? std::atoi(argv[i]) : fallback;
    };
    const int B = arg(1, 32), T = arg(2, 256), H = arg(3, 4), dh = arg(4, 64);

    Attention    a(B, T, H, dh, ml::Device::igpu());
    const double fwd = median_ms(a, [&] { a.forward(); });
    const double bwd = median_ms(a, [&] { a.backward(); });

    Attention gpu(2, T, H, dh, ml::Device::igpu()), cpu(2, T, H, dh, ml::Device::cpu());
    for (Attention* x : {&gpu, &cpu}) {
        x->forward();
        x->backward();
    }
    const double err = std::max(
        {error(gpu.o, cpu.o),
         error(gpu.dq, cpu.dq),
         error(gpu.dk, cpu.dk),
         error(gpu.dv, cpu.dv),
         error(gpu.d_scale, cpu.d_scale)}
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
