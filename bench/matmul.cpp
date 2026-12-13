// Microbenchmark: the three matrix products of a Dense layer, over small to large layers. Takes
// some seconds. Compare with bench/matmul_torch.py.
//
//   ML_IGPU_ARENA_MB=3000 ./build/release/bench_matmul [rows in out]     # default: a sweep
//
// rows = batch x sequence. The result is checked with random vectors: C r = A (B r) (Freivalds),
// which costs almost nothing next to the product itself.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include "common.hpp"

namespace {

using Vector = std::vector<double>;

// M v, or M^T v, for a matrix [rows, cols].
Vector times(const ml::Tensor& m, const Vector& v, bool transposed) {
    const std::int64_t rows = m.shape()[0], cols = m.shape()[1];
    const float*       p = m.f32();
    Vector             out(static_cast<std::size_t>(transposed ? cols : rows), 0.0);
    for (std::int64_t i = 0; i < rows; ++i) {
        double s = 0;
        for (std::int64_t j = 0; j < cols; ++j) {
            const double x = p[(i * cols) + j];
            if (transposed) {
                out[static_cast<std::size_t>(j)] += x * v[static_cast<std::size_t>(i)];
            } else {
                s += x * v[static_cast<std::size_t>(j)];
            }
        }
        if (!transposed) {
            out[static_cast<std::size_t>(i)] = s;
        }
    }
    return out;
}

// Relative error of c = op(a) op(b) on a random vector.
double product_error(
    const ml::Tensor& a, const ml::Tensor& b, const ml::Tensor& c, bool ta, bool tb
) {
    ml::Rng rng(9);
    Vector  r(static_cast<std::size_t>(c.shape()[1]));
    for (double& x : r) {
        x = rng.normal();
    }
    const Vector got = times(c, r, false), want = times(a, times(b, r, tb), ta);
    double       diff = 0, top = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        diff = std::max(diff, std::fabs(got[i] - want[i]));
        top  = std::max(top, std::fabs(want[i]));
    }
    return diff / top;
}

bool run(int m, int in, int out) {
    const ml::Device gpu = ml::Device::igpu();
    const ml::Tensor x   = bench::random({m, in}, 1).to(gpu);
    const ml::Tensor w   = bench::random({in, out}, 2).to(gpu);
    const ml::Tensor dy  = bench::random({m, out}, 3).to(gpu);
    ml::Tensor       y   = ml::Tensor::zeros({m, out}, ml::DType::F32, gpu);
    ml::Tensor       dx  = ml::Tensor::zeros({m, in}, ml::DType::F32, gpu);
    ml::Tensor       dw  = ml::Tensor::zeros({in, out}, ml::DType::F32, gpu);

    const auto forward = [&] {
        ml::ops::gemm(x, w, y);
    };
    const auto input = [&] {
        ml::ops::gemm(dy, w, dx, false, /*tb=*/true);
    };
    const auto weight = [&] {
        ml::ops::gemm(x, dy, dw, /*ta=*/true, false, /*acc=*/true);
    };
    forward();
    input();
    weight();
    const double err = std::max(
        {product_error(x, w, y, false, false),
         product_error(dy, w, dx, false, true),
         product_error(x, dy, dw, true, false)}
    );
    const double                flops = 2.0 * m * in * out;
    const std::array<double, 3> ms{
        bench::median_ms(y, forward, 7),
        bench::median_ms(y, input, 7),
        bench::median_ms(y, weight, 7)
    };
    std::printf("%6d %6d %6d", m, in, out);
    for (const double t : ms) {
        std::printf(" %9.2f ms %5.0f", t, flops / t / 1e6);
    }
    std::printf("   %.0e %s\n", err, err < 1e-4 ? "ok" : "WRONG");
    return err < 1e-4;
}

}  // namespace

int main(int argc, char** argv) try {
    std::printf("mllib matmul, ms and GFLOP/s\n");
    std::printf(
        "  rows     in    out      y = x W         dx = dy W^T       dW += x^T dy     error\n"
    );
    if (argc > 3) {
        return run(bench::arg(argc, argv, 1, 0),
                   bench::arg(argc, argv, 2, 0),
                   bench::arg(argc, argv, 3, 0))
                   ? 0
                   : 1;
    }
    bool ok = true;
    for (const int m : {512, 2048, 8192}) {
        for (const auto& [in, out] : std::vector<std::pair<int, int>>{
                 {128, 128},
                 {256, 256},
                 {256, 1408},
                 {704, 256},
                 {512, 512},
                 {512, 2816},
                 {1408, 512},
                 {1024, 1024},
                 {1024, 5632},
             }) {
            ok = run(m, in, out) && ok;
        }
    }
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
