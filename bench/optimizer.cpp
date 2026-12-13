// Microbenchmark: gradient norm and Adam alone, on the parameter shapes of examples/llama (2.1M
// values in 18 tensors). Takes about a second. Compare with bench/optimizer_torch.py.
//
//   ./build/release/bench_optimizer [d ff vocab layers]     # default 256 704 1024 2

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include "common.hpp"

namespace {

struct Parameters {
    std::vector<ml::Tensor> w, g, m, v;

    Parameters(const std::vector<ml::Shape>& shapes, ml::Device device) {
        std::uint64_t seed = 0;
        for (const ml::Shape& s : shapes) {
            w.push_back(bench::random(s, ++seed).to(device));
            g.push_back(bench::random(s, ++seed).to(device));
            m.push_back(ml::Tensor::zeros(s, ml::DType::F32, device));
            v.push_back(ml::Tensor::zeros(s, ml::DType::F32, device));
        }
    }
    float norm() {
        std::vector<const ml::Tensor*> grads;
        for (const ml::Tensor& t : g) {
            grads.push_back(&t);
        }
        ml::Tensor sum = ml::Tensor::zeros({1}, ml::DType::F32, g[0].device());
        ml::ops::sum_squares_acc(grads, sum);
        return std::sqrt(sum.f32()[0]);
    }
    void adam() {
        std::vector<ml::ops::AdamItem> items;
        for (std::size_t i = 0; i < w.size(); ++i) {
            items.push_back({&w[i], &g[i], &m[i], &v[i], w[i].shape().rank() == 2});
        }
        ml::cpu::AdamArgs a{};
        a.lr           = 1e-3F;
        a.beta1        = 0.9F;
        a.beta2        = 0.95F;
        a.eps          = 1e-8F;
        a.weight_decay = 0.1F;
        a.bias1        = 0.1F;
        a.bias2        = 0.05F;
        ml::ops::adam_multi(items, a);
    }
};

}  // namespace

int main(int argc, char** argv) try {
    const int              d      = bench::arg(argc, argv, 1, 256);
    const int              ff     = bench::arg(argc, argv, 2, 704);
    const int              vocab  = bench::arg(argc, argv, 3, 1024);
    const int              layers = bench::arg(argc, argv, 4, 2);
    std::vector<ml::Shape> shapes{{vocab, d}, {d, vocab}, {d}};
    for (int i = 0; i < layers; ++i) {
        shapes.insert(
            shapes.end(), {{d, d}, {d, d}, {d, d}, {d, d}, {d, 2 * ff}, {ff, d}, {d}, {d}}
        );
    }

    Parameters gpu(shapes, ml::Device::igpu()), cpu(shapes, ml::Device::cpu());
    double     err = std::fabs(gpu.norm() / cpu.norm() - 1);
    gpu.adam();
    cpu.adam();
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        err = std::max(
            {err,
             bench::error(gpu.w[i], cpu.w[i]),
             bench::error(gpu.m[i], cpu.m[i]),
             bench::error(gpu.v[i], cpu.v[i])}
        );
        for (const float x : gpu.g[i].to_vector()) {
            err = x == 0 ? err : 1;  // the step zeroes the gradients
        }
    }

    const double norm = bench::median_ms(gpu.w[0], [&] { (void)gpu.norm(); });
    const double adam = bench::median_ms(gpu.w[0], [&] { gpu.adam(); });
    std::printf(
        "mllib optimizer, %zu tensors: gradient norm %.3f ms  Adam %.3f ms  total %.3f ms  error "
        "%.1e %s\n",
        shapes.size(),
        norm,
        adam,
        norm + adam,
        err,
        err < 1e-5 ? "ok" : "WRONG"
    );
    return err < 1e-5 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
