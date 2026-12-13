// Microbenchmark: the embedding's backward pass alone (add every token's gradient row to the row
// of its id), at the shapes of examples/llama. Takes about a second. Compare with
// bench/embedding_torch.py.
//
//   ./build/release/bench_embedding [tokens vocab d]     # default 8192 1024 256
//
// Ids are log-uniform, so a few are very frequent, as in text. The error is against the CPU kernel.

#include <cmath>
#include <cstdio>
#include <exception>

#include "common.hpp"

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

}  // namespace

int main(int argc, char** argv) try {
    const int        n     = bench::arg(argc, argv, 1, 8192);
    const int        vocab = bench::arg(argc, argv, 2, 1024);
    const int        d     = bench::arg(argc, argv, 3, 256);
    const ml::Device gpu   = ml::Device::igpu();

    const ml::Tensor dy  = bench::random({n, d}, 1);
    const ml::Tensor ids = token_ids(n, vocab), gpu_ids = ids.to(gpu), gpu_dy = dy.to(gpu);

    ml::Tensor want = ml::Tensor::zeros({vocab, d});
    ml::Tensor got  = ml::Tensor::zeros({vocab, d}, ml::DType::F32, gpu);
    ml::ops::embedding_bwd(ids, dy, want);
    ml::ops::embedding_bwd(gpu_ids, gpu_dy, got);
    const double err = bench::error(got, want);

    const double ms = bench::median_ms(got, [&] { ml::ops::embedding_bwd(gpu_ids, gpu_dy, got); });
    std::printf(
        "mllib embedding backward, %d tokens, vocab %d, d %d: %.3f ms  error %.1e %s\n",
        n,
        vocab,
        d,
        ms,
        err,
        err < 1e-5 ? "ok" : "WRONG"
    );
    return err < 1e-5 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
