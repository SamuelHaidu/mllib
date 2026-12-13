// Microbenchmark: softmax cross-entropy alone, value and gradient in one call, at the shapes of
// examples/llama. Takes about a second. Compare with bench/loss_torch.py.
//
//   ./build/release/bench_loss [rows vocab masked]     # default 8192 1024 0; masked 1: half the
//   rows

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>

#include "common.hpp"

int main(int argc, char** argv) try {
    const int        m      = bench::arg(argc, argv, 1, 8192);
    const int        V      = bench::arg(argc, argv, 2, 1024);
    const bool       masked = bench::arg(argc, argv, 3, 0) != 0;
    const ml::Device gpu    = ml::Device::igpu();

    const ml::Tensor logits = bench::random({m, V}, 1);
    ml::Tensor       target = ml::Tensor::empty({m}, ml::DType::I32), mask;
    for (int r = 0; r < m; ++r) {
        target.i32()[r] = static_cast<std::int32_t>(std::int64_t{r} * 7919 % V);
    }
    if (masked) {
        mask = ml::Tensor::empty({m});
        for (int r = 0; r < m; ++r) {
            mask.f32()[r] = r % 2 == 0 ? 1.0F : 0.0F;
        }
    }
    const ml::Tensor gpu_logits = logits.to(gpu), gpu_target = target.to(gpu);
    const ml::Tensor gpu_mask = masked ? mask.to(gpu) : ml::Tensor{};

    ml::Tensor   want      = ml::Tensor::zeros({m, V});
    ml::Tensor   got       = ml::Tensor::zeros({m, V}, ml::DType::F32, gpu);
    const double want_loss = ml::ops::softmax_xent(logits, target, mask, want);
    const double loss      = ml::ops::softmax_xent(gpu_logits, gpu_target, gpu_mask, got);
    const double err       = std::max(bench::error(got, want), std::fabs(loss / want_loss - 1));

    const double ms = bench::median_ms(got, [&] {
        (void)ml::ops::softmax_xent(gpu_logits, gpu_target, gpu_mask, got);
    });
    std::printf(
        "mllib cross-entropy %dx%d%s: %.3f ms  error %.1e %s\n",
        m,
        V,
        masked ? " masked" : "",
        ms,
        err,
        err < 1e-5 ? "ok" : "WRONG"
    );
    return err < 1e-5 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
