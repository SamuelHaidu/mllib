// Microbenchmark: the embedding's backward pass alone (add every token's gradient row to the row
// of its id), at the shapes of examples/llama. Takes about a second. Compare with
// bench/embedding_torch.py.
//
//   ./build/release/bench_embedding [tokens vocab d]     # default 8192 1024 256
//
// Ids are log-uniform, so a few are very frequent, as in text. The error is against the CPU kernel.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

#include "ml/ml.hpp"

namespace {

ml::Tensor token_ids(int n, int vocab) {  // the formula of embedding_torch.py
    ml::Tensor ids = ml::Tensor::empty({n}, ml::DType::I32);
    for (int i = 0; i < n; ++i) {
        const auto bits = static_cast<std::uint32_t>(static_cast<std::uint64_t>(i) * 2654435761ULL);
        const double u  = static_cast<double>(bits) / 4294967296.0;
        ids.i32()[i]    = static_cast<std::int32_t>(std::pow(vocab, u)) - 1;
    }
    return ids;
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
    const int        n = arg(1, 8192), vocab = arg(2, 1024), d = arg(3, 256);
    const ml::Device gpu = ml::Device::igpu();

    ml::Rng    rng(1);
    ml::Tensor dy = ml::Tensor::empty({n, d});
    for (std::int64_t i = 0; i < dy.numel(); ++i) {
        dy.f32()[i] = static_cast<float>(rng.normal());
    }
    const ml::Tensor ids = token_ids(n, vocab), gpu_ids = ids.to(gpu), gpu_dy = dy.to(gpu);

    ml::Tensor want = ml::Tensor::zeros({vocab, d});
    ml::Tensor got  = ml::Tensor::zeros({vocab, d}, ml::DType::F32, gpu);
    ml::ops::embedding_bwd(ids, dy, want);
    ml::ops::embedding_bwd(gpu_ids, gpu_dy, got);
    const double err = error(got, want);

    std::vector<double> ms;
    for (int i = 0; i < 30; ++i) {
        const double t0 = ml::monotonic_seconds();
        ml::ops::embedding_bwd(gpu_ids, gpu_dy, got);
        (void)got.raw();  // wait for the GPU
        ms.push_back(1e3 * (ml::monotonic_seconds() - t0));
    }
    std::sort(ms.begin(), ms.end());
    std::printf(
        "mllib embedding backward, %d tokens, vocab %d, d %d: %.3f ms  error %.1e %s\n",
        n,
        vocab,
        d,
        ms[ms.size() / 2],
        err,
        err < 1e-5 ? "ok" : "WRONG"
    );
    return err < 1e-5 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
