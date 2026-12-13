#pragma once
// Shared by the microbenchmarks.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "ml/ml.hpp"

namespace bench {

// argv[i] as an integer, or the fallback.
inline int arg(int argc, char** argv, int i, int fallback) {
    return argc > i ? std::atoi(argv[i]) : fallback;
}

inline ml::Tensor random(const ml::Shape& s, std::uint64_t seed) {
    ml::Rng    rng(seed);
    ml::Tensor x = ml::Tensor::empty(s);
    for (std::int64_t i = 0; i < x.numel(); ++i) {
        x.f32()[i] = static_cast<float>(rng.normal());
    }
    return x;
}

// Largest difference relative to the largest entry: a fast wrong kernel is worth nothing.
inline double error(const ml::Tensor& got, const ml::Tensor& want) {
    const std::vector<float> a = got.to_vector(), b = want.to_vector();
    double                   diff = 0, top = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(static_cast<double>(a[i]) - b[i]));
        top  = std::max(top, std::fabs(static_cast<double>(b[i])));
    }
    return std::isfinite(diff) ? diff / top : std::numeric_limits<double>::infinity();
}

// Median wall time of run(), waiting for the GPU (through any GPU tensor) before and after.
template <class F>
double median_ms(const ml::Tensor& on_gpu, F run, int repeats = 20) {
    std::vector<double> ms;
    for (int i = 0; i < repeats + 2; ++i) {
        (void)on_gpu.raw();
        const double t0 = ml::monotonic_seconds();
        run();
        (void)on_gpu.raw();
        if (i >= 2) {  // the first calls compile the kernels
            ms.push_back(1e3 * (ml::monotonic_seconds() - t0));
        }
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

}  // namespace bench
