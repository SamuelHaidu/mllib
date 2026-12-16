// The iGPU backend against the CPU reference: every op on identical inputs (outputs and in-place
// inputs compared), then a small nGPT trained a few steps on each device (same losses).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "check.hpp"
#include "ml/ml.hpp"

namespace {

using ml::Device;
using ml::Shape;
using ml::Tensor;

Tensor rnd(const Shape& s, std::uint64_t seed, float lo = -1, float hi = 1) {
    ml::Rng rng(seed);
    Tensor  t = Tensor::empty(s);
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.f32()[i] = lo + (hi - lo) * static_cast<float>(rng.uniform());
    }
    return t;
}

Tensor ids(const Shape& s, int vocab, std::uint64_t seed) {
    ml::Rng rng(seed);
    Tensor  t = Tensor::empty(s, ml::DType::I32);
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.i32()[i] = static_cast<int>(rng.below(static_cast<std::uint64_t>(vocab)));
    }
    return t;
}

Tensor mask(const Shape& s, std::uint64_t seed) {
    ml::Rng rng(seed);
    Tensor  t = Tensor::empty(s);
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.f32()[i] = rng.uniform() < 0.6 ? 1.0F : 0.0F;
    }
    return t;
}

// max |a - b| / max(max |a|, 1e-6), F32 tensors
double rel_diff(const Tensor& a, const Tensor& b) {
    if (a.dtype() != ml::DType::F32) {
        return 0;
    }
    const std::vector<float> x = a.to_vector(), y = b.to_vector();
    double                   d = 0, s = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        d = std::max(d, static_cast<double>(std::fabs(x[i] - y[i])));
        s = std::max(s, static_cast<double>(std::fabs(x[i])));
    }
    return d / std::max(s, 1e-6);
}

using Fn = std::function<double(std::vector<Tensor>& in, std::vector<Tensor>& out)>;

// Runs f on the CPU and on the iGPU from the same inputs; compares every input (in-place ops),
// every output and the returned scalar.
void same(
    const char*                name,
    const std::vector<Tensor>& inputs,
    const std::vector<Shape>&  outs,
    Fn                         f,
    double                     tol = 1e-4
) {
    std::vector<Tensor> ic, ig, oc, og;
    for (const Tensor& t : inputs) {
        ic.push_back(t.clone());
        ig.push_back(t.to(Device::igpu()));
    }
    for (const Shape& s : outs) {
        oc.push_back(Tensor::zeros(s));
        og.push_back(Tensor::zeros(s, ml::DType::F32, Device::igpu()));
    }
    const double rc    = f(ic, oc);
    const double rg    = f(ig, og);
    double       worst = std::fabs(rc - rg) / std::max(std::fabs(rc), 1e-6);
    for (std::size_t i = 0; i < ic.size(); ++i) {
        worst = std::max(worst, rel_diff(ic[i], ig[i]));
    }
    for (std::size_t i = 0; i < oc.size(); ++i) {
        worst = std::max(worst, rel_diff(oc[i], og[i]));
    }
    std::printf("  %-34s %.1e\n", name, worst);
    CHECK(worst < tol);
}

void ops_match() {
    namespace o = ml::ops;
    // GEMM: assembly-aligned shapes (m%16, n%32, k%16) and odd shapes, every transpose.
    for (const auto& [m, n, k] : std::vector<std::array<int, 3>>{
             {64, 96, 48},
             {13, 7, 5},
             {256, 128, 64},
             {70, 100, 53},
             {1030, 1060, 900},
             // few columns or a short sum (temperature weights) with many rows
             {128, 8, 6000},
             {50, 3, 4500},
             {6000, 8, 128},
             {6000, 128, 8}
         }) {
        for (int t = 0; t < 4; ++t) {
            const bool ta = (t & 1) != 0, tb = (t & 2) != 0;
            for (const bool acc : {false, true}) {
                char name[64];
                std::snprintf(
                    name,
                    sizeof name,
                    "gemm %dx%dx%d%s%s%s",
                    m,
                    n,
                    k,
                    ta ? " ta" : "",
                    tb ? " tb" : "",
                    acc ? " acc" : ""
                );
                same(
                    name,
                    {rnd(ta ? Shape{k, m} : Shape{m, k}, 1),
                     rnd(tb ? Shape{n, k} : Shape{k, n}, 2),
                     rnd({m, n}, 3)},
                    {},
                    [&](auto& in, auto&) {
                        o::gemm(in[0], in[1], in[2], ta, tb, acc);
                        return 0.0;
                    }
                );
            }
        }
    }
    same(
        "add_row_vector / mul_row_vector",
        {rnd({9, 12}, 4), rnd({12}, 5)},
        {},
        [](auto& in, auto&) {
            o::add_row_vector(in[0], in[1]);
            o::mul_row_vector(in[0], in[1]);
            return 0.0;
        }
    );
    same(
        "col_sums / col_dots",
        {rnd({9, 12}, 6), rnd({9, 12}, 7), rnd({12}, 8)},
        {},
        [](auto& in, auto&) {
            o::col_sums(in[0], in[2]);
            o::col_dots(in[0], in[1], in[2]);
            return 0.0;
        }
    );
    same(
        "normalize_rows fwd + bwd",
        {rnd({9, 12}, 9), rnd({9, 12}, 10)},
        {{9, 12}, {9}, {9, 12}},
        [](auto& in, auto& out) {
            o::normalize_rows_fwd(in[0], out[0], out[1]);
            o::normalize_rows_bwd(out[0], out[1], in[1], out[2]);
            return 0.0;
        }
    );
    same(
        "sigmoid / softplus fwd + bwd",
        {rnd({50}, 11, -4, 4), rnd({50}, 12)},
        {{50}, {50}, {50}, {50}},
        [](auto& in, auto& out) {
            o::sigmoid_fwd(in[0], out[0]);
            o::sigmoid_bwd(out[0], in[1], out[1]);
            o::softplus_fwd(in[0], out[2]);
            o::softplus_bwd(in[0], in[1], out[3]);
            return 0.0;
        }
    );
    for (const bool rope : {false, true}) {
        // z [2, 5, 2 groups x 2 x 6 pairs], t [2, 5, 2] > 0, kappa [2]
        same(
            rope ? "sincos fwd + bwd (rope)" : "sincos fwd + bwd",
            {rnd({2, 5, 24}, 13),
             rnd({2, 5, 2}, 14, 0.5F, 6),
             rnd({2}, 15, 0.5F, 1.5F),
             rnd({2, 5, 24}, 16),
             rnd({2}, 17)},
            {{2, 5, 24}, {2, 5, 24}, {2, 5, 2}},
            [rope](auto& in, auto& out) {
                o::sincos_fwd(in[0], in[1], in[2], out[0], 2, rope, 100.0F);
                o::sincos_bwd(in[0], in[1], in[2], out[0], in[3], out[1], out[2], in[4], 2);
                return 0.0;
            }
        );
    }
    for (const int P : {8, 4, 2}) {  // the one-lane-per-pair kernels; 3 x 7 rows leave a tail
        const int  groups = 128 / (2 * P) > 8 ? 8 : 128 / (2 * P), width = groups * 2 * P;
        const auto name = "sincos fwd + bwd, " + std::to_string(P) + " pairs (rope)";
        same(
            name.c_str(),
            {rnd({3, 7, width}, 84),
             rnd({3, 7, groups}, 85, 0.5F, 6),
             rnd({groups}, 86, 0.5F, 1.5F),
             rnd({3, 7, width}, 87),
             rnd({groups}, 88)},
            {{3, 7, width}, {3, 7, width}, {3, 7, groups}},
            [groups](auto& in, auto& out) {
                o::sincos_fwd(in[0], in[1], in[2], out[0], groups, true, 100.0F);
                o::sincos_bwd(in[0], in[1], in[2], out[0], in[3], out[1], out[2], in[4], groups);
                return 0.0;
            }
        );
    }
    same(
        "stream_update fwd + bwd",
        {rnd({7, 16}, 18), rnd({7, 16}, 19), rnd({16}, 20), rnd({7, 16}, 21), rnd({16}, 22)},
        {{7, 16}, {7}, {7, 16}, {7, 16}},
        [](auto& in, auto& out) {
            o::stream_update_fwd(in[0], in[1], in[2], out[0], out[1]);
            o::stream_update_bwd(in[0], in[1], in[2], out[0], out[1], in[3], out[2], out[3], in[4]);
            return 0.0;
        }
    );
    same(
        "temperature fwd + bwd",
        {rnd({300, 5}, 60),
         rnd({5}, 61),
         rnd({5}, 62),
         rnd({300, 5}, 63),
         rnd({5}, 64),
         rnd({5}, 65)},
        {{300, 5}, {300, 5}, {300, 5}},
        [](auto& in, auto& out) {
            o::temperature_fwd(in[0], in[1], in[2], out[0], out[1]);
            o::temperature_bwd(in[0], out[0], in[1], in[2], in[3], out[2], in[4], in[5]);
            return 0.0;
        }
    );
    same(
        "attention fwd + bwd, window 3",
        {rnd({2, 7, 8}, 70),
         rnd({2, 7, 8}, 71),
         rnd({2, 7, 8}, 72),
         rnd({2}, 73, 1, 4),
         rnd({2, 7, 8}, 74),
         rnd({2}, 75)},
        {{2, 7, 8}, {2, 2, 7, 3}, {2, 7, 8}, {2, 7, 8}, {2, 7, 8}},
        [](auto& in, auto& out) {
            o::fill(out[1], 0.0F);  // entries outside the window are never written
            o::attention_fwd(in[0], in[1], in[2], in[3], out[0], out[1], 3);
            o::attention_bwd(
                in[0], in[1], in[2], in[3], out[1], in[4], out[2], out[3], out[4], in[5], 3
            );
            return 0.0;
        }
    );
    // The last tiles of a head overlap: every remainder of T and dh by 4, 16 and 32 matters. The
    // layout of probs is the device's own, so it is not compared.
    struct Heads {
        std::int64_t B, T, H, dh;
    };
    for (const Heads& a :
         {Heads{2, 6, 2, 4},
          {2, 20, 2, 64},
          {2, 32, 2, 64},
          {3, 33, 2, 32},
          {2, 40, 3, 48},
          {2, 45, 3, 20},
          {1, 50, 2, 33},
          {2, 100, 2, 100},
          {2, 128, 4, 32},
          {3, 250, 2, 36},
          {7, 254, 7, 32},
          // heads of 16: unpadded inputs, 32-column output tiles cut back (rows not a multiple
          // of 4 take the aside path; one head reads past the row end)
          {3, 96, 8, 16},
          {2, 45, 3, 16},
          {2, 33, 1, 16},
          {1, 70, 2, 16}}) {
        const Shape       x{a.B, a.T, a.H * a.dh};
        const std::string name =
            "attention fwd + bwd, T " + std::to_string(a.T) + " head " + std::to_string(a.dh);
        same(
            name.c_str(),
            {rnd(x, 81), rnd(x, 82), rnd(x, 83), rnd({a.H}, 84, 0.1F, 1), rnd(x, 85), rnd({a.H}, 86)
            },
            {x, x, x, x},
            [&](auto& in, auto& out) {
                Tensor probs =
                    Tensor::empty(o::attention_probs_shape(x, a.H), ml::DType::F32, in[0].device());
                o::attention_fwd(in[0], in[1], in[2], in[3], out[0], probs);
                o::attention_bwd(
                    in[0], in[1], in[2], in[3], probs, in[4], out[1], out[2], out[3], in[5]
                );
                return 0.0;
            }
        );
    }
    same(
        "banded attention fwd + bwd, T 1024, window 64",
        {rnd({2, 1024, 64}, 87),
         rnd({2, 1024, 64}, 88),
         rnd({2, 1024, 64}, 89),
         rnd({4}, 90, 1, 4),
         rnd({2, 1024, 64}, 91),
         rnd({4}, 92)},
        {{2, 1024, 64}, {2, 4, 1024, 64}, {2, 1024, 64}, {2, 1024, 64}, {2, 1024, 64}},
        [](auto& in, auto& out) {
            o::attention_fwd(in[0], in[1], in[2], in[3], out[0], out[1], 64);
            o::attention_bwd(
                in[0], in[1], in[2], in[3], out[1], in[4], out[2], out[3], out[4], in[5], 64
            );
            return 0.0;
        }
    );
    same(
        "rglru fwd + bwd, mul",
        {rnd({3, 9, 8}, 93),
         rnd({3, 9, 8}, 94, 0, 1),
         rnd({8}, 95, -6, -1),
         rnd({3, 8}, 96),
         rnd({3, 9, 8}, 97),
         rnd({8}, 98)},
        {{3, 9, 8}, {3, 8}, {3, 9, 8}, {3, 9, 8}, {3, 9, 8}},
        [](auto& in, auto& out) {
            o::rglru_fwd(in[0], in[1], in[2], in[3], out[0], out[1], 8.0F);
            o::rglru_bwd(in[0], in[1], in[2], in[3], out[0], in[4], out[2], out[3], in[5], 8.0F);
            o::mul(out[2], in[4], out[4]);
            return 0.0;
        }
    );
    // 21: rows that are not aligned, a partial last thread. T 300: split into blocks of tokens.
    for (const auto& [d, T] : {std::pair<std::int64_t, std::int64_t>{32, 9}, {21, 9}, {21, 300}}) {
        const Shape       x{3, T, d};
        const std::string name =
            "gated_lru, width " + std::to_string(d) + ", T " + std::to_string(T);
        same(
            name.c_str(),
            {rnd(x, 191),
             rnd(x, 192),
             rnd(x, 193),
             rnd(x, 194),
             rnd({d}, 195),
             rnd({d}, 196),
             rnd({d}, 197),
             rnd({d}, 198, -6, -1),
             rnd({3, d}, 199),
             rnd(x, 200)},
            {x, {3, d}, x, {d}, {d}, {d}, {d}},
            [](auto& in, auto& out) {
                const o::GatedLru a{
                    in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7], {}, in[8], 8.0F
                };
                o::gated_lru_fwd(a, out[0], out[1], out[2]);
                o::GatedLruGrads grad{
                    in[0], in[1], in[2], in[3], out[3], out[4], out[5], out[6], {}
                };  // in place, as RecurrentBlock does
                o::gated_lru_bwd(a, out[0], in[9], grad);
                return 0.0;
            }
        );
    }
    for (const auto& [w, T] : {std::pair<std::int64_t, std::int64_t>{32, 9}, {21, 9}, {21, 300}}) {
        const Shape       x{3, T, 2 * w}, r{3, T, w};
        const std::string name =
            "gated_lru (complex), width " + std::to_string(w) + ", T " + std::to_string(T);
        same(
            name.c_str(),
            {rnd(x, 211),
             rnd(x, 212),
             rnd(r, 213),
             rnd(x, 214),
             rnd({2 * w}, 215),
             rnd({w}, 216),
             rnd({2 * w}, 217),
             rnd({w}, 218, -6, -1),
             rnd({w}, 219, 0, 0.4F),
             rnd({3, 2 * w}, 220),
             rnd(x, 221)},
            {x, {3, 2 * w}, x, {2 * w}, {w}, {2 * w}, {w}, {w}},
            [](auto& in, auto& out) {
                const o::GatedLru a{
                    in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7], in[8], in[9], 8.0F
                };
                o::gated_lru_fwd(a, out[0], out[1], out[2]);
                o::GatedLruGrads grad{
                    in[0], in[1], in[2], in[3], out[3], out[4], out[5], out[6], out[7]
                };
                o::gated_lru_bwd(a, out[0], in[10], grad);
                return 0.0;
            }
        );
        const std::string plain = "clru fwd + bwd, width " + std::to_string(w);
        same(
            plain.c_str(),
            {rnd(x, 222),
             rnd({w}, 223, -6, -1),
             rnd({w}, 224, 0, 3),
             rnd({3, 2 * w}, 225),
             rnd(x, 226)},
            {x, {3, 2 * w}, x, {w}, {w}},
            [](auto& in, auto& out) {
                o::clru_fwd(in[0], in[1], in[2], in[3], out[0], out[1]);
                o::clru_bwd(in[0], in[1], in[2], in[3], out[0], in[4], out[2], out[3], out[4]);
                return 0.0;
            }
        );
    }
    same(
        "crglru fwd + bwd",
        {rnd({3, 9, 16}, 101),
         rnd({3, 9, 8}, 102, 0, 1),
         rnd({8}, 103, -6, -1),
         rnd({8}, 104, 0, 0.4F),
         rnd({3, 16}, 105),
         rnd({3, 9, 16}, 106),
         rnd({8}, 107),
         rnd({8}, 108)},
        {{3, 9, 16}, {3, 16}, {3, 9, 16}, {3, 9, 8}},
        [](auto& in, auto& out) {
            o::crglru_fwd(in[0], in[1], in[2], in[3], in[4], out[0], out[1], 8.0F);
            o::crglru_bwd(
                in[0], in[1], in[2], in[3], in[4], out[0], in[5], out[2], out[3], in[6], in[7], 8.0F
            );
            return 0.0;
        }
    );
    same(
        "rmsnorm fwd + bwd",
        {rnd({37, 24}, 111), rnd({24}, 112, 0.5F, 1.5F), rnd({37, 24}, 113), rnd({24}, 114)},
        {{37, 24}, {37}, {37, 24}},
        [](auto& in, auto& out) {
            o::rmsnorm_fwd(in[0], in[1], out[0], out[1], 1e-6F);
            o::rmsnorm_bwd(in[0], in[1], out[1], in[2], out[2], in[3]);
            return 0.0;
        }
    );
    same(
        "muon kernels (transposed write / read)",
        {rnd({20, 30}, 161), rnd({20, 30}, 162), rnd({30, 20}, 163), rnd({20, 30}, 165)},
        {{3}, {30, 20}},
        [](auto& in, auto& out) {
            o::muon_momentum(in[0], in[1], in[2], out[0], /*trans=*/true, 0.95F);
            o::muon_normalize(in[2], out[0], 1e-14F);
            o::lincomb(in[2], in[2], out[1], 3.4F, -1.5F);
            o::muon_update(in[3], in[0], out[1], /*trans=*/true, 0.01F, 0.999F);
            return 0.0;
        }
    );
    same(
        "gemm_batched (mixed shapes, epilogue)",
        {rnd({70, 40}, 171), rnd({40, 40}, 172), rnd({130, 20}, 173), rnd({20, 20}, 174)},
        {{40, 40}, {70, 40}, {20, 20}, {130, 20}},
        [](auto& in, auto& out) {
            ml::ops::GemmBatch g;
            g.items.push_back({&in[0], true, &in[0], false, &out[0], nullptr, 0.0F, 1.0F});
            g.items.push_back({&in[0], false, &in[1], false, &out[1], &in[0], 3.4F, 1.0F});
            g.items.push_back({&in[3], false, &in[3], true, &out[2], &in[3], -4.7F, 2.0F});
            g.items.push_back({&in[2], true, &in[2], false, &out[2], nullptr, 0.0F, 1.0F});
            g.items.pop_back();
            g.items.push_back({&in[2], false, &in[3], false, &out[3], &in[2], 3.4F, 1.0F});
            ml::ops::gemm_batched(g);
            ml::ops::gemm_batched(g);  // second call reuses the descriptor table
            return 0.0;
        }
    );
    same(
        "newton_schulz (assembly and other sizes)",
        {rnd({96, 64}, 181, 0, 0.01F),
         rnd({100, 64}, 182, 0, 0.01F),
         rnd({48, 48}, 183, 0, 0.01F),
         rnd({70, 40}, 184, 0, 0.01F)},
        {{96, 64}, {100, 64}, {48, 48}, {70, 40}},
        [](auto& in, auto& out) {
            ml::ops::NewtonSchulz ns;
            for (std::size_t i = 0; i < in.size(); ++i) {
                const std::int64_t n       = in[i].shape()[1];
                const auto         scratch = [&] {
                    return Tensor::zeros({n, n}, ml::DType::F32, in[i].device());
                };
                ns.items.push_back({in[i], out[i], scratch(), scratch()});
            }
            ml::ops::newton_schulz(ns, 3);
            ml::ops::newton_schulz(ns, 2);  // from x again, with the batches of the first call
            return 0.0;
        }
    );
    same(
        "cglru fwd + bwd, concat / split",
        {rnd({3, 9, 32}, 151, -2, 2), rnd({3, 16}, 152), rnd({3, 9, 16}, 153), rnd({3, 9, 5}, 154)},
        {{3, 9, 16}, {3, 16}, {3, 9, 32}, {3, 9, 21}, {3, 9, 16}, {3, 9, 5}},
        [](auto& in, auto& out) {
            o::cglru_fwd(in[0], in[1], out[0], out[1]);
            o::cglru_bwd(in[0], in[1], out[0], in[2], out[2]);
            o::concat_cols(out[0], in[3], out[3]);
            o::split_cols(out[3], out[4], out[5]);
            return 0.0;
        }
    );
    same(
        "pair_mul fwd + bwd",
        {rnd({13, 20}, 141), rnd({13, 10}, 142, 0, 1), rnd({13, 20}, 143)},
        {{13, 20}, {13, 20}, {13, 10}},
        [](auto& in, auto& out) {
            o::pair_mul_fwd(in[0], in[1], out[0]);
            o::pair_mul_bwd(in[0], in[1], in[2], out[1], out[2]);
            return 0.0;
        }
    );
    same(
        "decode: rope offset + cache + attend_one",
        {rnd({5, 1, 64}, 161), rnd({5, 9, 64}, 162), rnd({5, 9, 64}, 163), rnd({4}, 164)},
        {{5, 1, 64}, {5, 9, 64}, {5, 1, 64}, {5, 1, 64}},
        [](auto& in, auto& out) {
            o::rope_fwd(in[0], out[0], 4, 10000.0F, 6);
            o::copy(in[1], out[1]);
            o::cache_write(out[0], out[1], 6);
            o::attend_one(out[0], out[1], in[2], in[3], out[2], 6, 0);
            o::attend_one(out[0], out[1], in[2], in[3], out[3], 6, 4);
            return 0.0;
        }
    );
    for (const int dh : {12, 16, 32, 48}) {  // 16 and 32 have a kernel of their own
        const int d = 2 * dh;
        same(
            "attend_one",
            {rnd({3, 1, d}, 165), rnd({3, 9, d}, 166), rnd({3, 9, d}, 167), rnd({2}, 168)},
            {{3, 1, d}, {3, 1, d}},
            [](auto& in, auto& out) {
                o::attend_one(in[0], in[1], in[2], in[3], out[0], 8, 0);
                o::attend_one(in[0], in[1], in[2], in[3], out[1], 7, 5);
                return 0.0;
            }
        );
    }
    same(
        "scale_rows + row_dots",
        {rnd({9, 13}, 151), rnd({9}, 152), rnd({9, 13}, 153)},
        {{9, 13}, {9}},
        [](auto& in, auto& out) {
            o::scale_rows(in[0], in[1], out[0], false);
            o::scale_rows(in[2], in[1], out[0], true);
            o::row_dots(in[0], in[2], out[1]);
            return 0.0;
        }
    );
    same(
        "rope fwd + bwd",
        {rnd({2, 7, 12}, 141), rnd({2, 7, 12}, 142)},
        {{2, 7, 12}, {2, 7, 12}},
        [](auto& in, auto& out) {
            o::rope_fwd(in[0], out[0], 2, 10000.0F);
            o::rope_bwd(in[1], out[1], 2, 10000.0F);
            return 0.0;
        }
    );
    same(
        "gelu fwd + bwd",
        {rnd({13, 20}, 131, -4, 4), rnd({13, 20}, 132)},
        {{13, 20}, {13, 20}},
        [](auto& in, auto& out) {
            o::gelu_fwd(in[0], out[0]);
            o::gelu_bwd(in[0], in[1], out[1]);
            return 0.0;
        }
    );
    same(
        "swiglu fwd + bwd",
        {rnd({13, 40}, 121, -3, 3), rnd({13, 20}, 122)},
        {{13, 20}, {13, 40}},
        [](auto& in, auto& out) {
            o::swiglu_fwd(in[0], out[0]);
            o::swiglu_bwd(in[0], in[1], out[1]);
            return 0.0;
        }
    );
    same(  // in place, as SwiGLU::backward does it
        "swiglu bwd in place",
        {rnd({3, 5, 12}, 92), rnd({3, 5, 6}, 93)},
        {},
        [](auto& in, auto&) {
            o::swiglu_bwd(in[0], in[1], in[0]);
            return 0.0;
        }
    );
    same(
        "lru fwd + bwd",
        {rnd({3, 9, 8}, 76), rnd({8}, 77, -5, 0), rnd({3, 8}, 78), rnd({3, 9, 8}, 79), rnd({8}, 80)
        },
        {{3, 9, 8}, {3, 8}, {3, 9, 8}},
        [](auto& in, auto& out) {
            o::lru_fwd(in[0], in[1], in[2], out[0], out[1]);
            o::lru_bwd(in[0], in[1], in[2], out[0], in[3], out[2], in[4]);
            return 0.0;
        }
    );
    same(
        "embedding fwd + bwd",
        {ids({3, 5}, 7, 29), rnd({7, 6}, 30), rnd({3, 5, 6}, 31), rnd({7, 6}, 32)},
        {{3, 5, 6}},
        [](auto& in, auto& out) {
            o::embedding_fwd(in[0], in[1], out[0]);
            o::embedding_bwd(in[0], in[2], in[3]);
            return 0.0;
        }
    );
    same(  // ids with more than one chunk of 64 rows (summed in parts), and d past one slab
        "embedding bwd, many rows per id",
        {ids({4, 100}, 3, 81), rnd({4, 100, 70}, 82), rnd({3, 70}, 83)},
        {},
        [](auto& in, auto&) {
            o::embedding_bwd(in[0], in[1], in[2]);
            return 0.0;
        }
    );
    same(
        "softmax_xent + accuracies",
        {rnd({3, 5, 9}, 33, -3, 3), ids({3, 5}, 9, 34), mask({3, 5}, 35)},
        {{3, 5, 9}},
        [](auto& in, auto& out) {
            return o::softmax_xent(in[0], in[1], in[2], out[0], 0.7F)
                   + 10.0 * o::token_accuracy(in[0], in[1], in[2])
                   + 100.0 * o::sequence_accuracy(in[0], in[1], in[2]);
        }
    );
    same(
        "softmax_xent, the gradient over the logits",
        {rnd({3, 5, 40}, 33, -3, 3), ids({3, 5}, 40, 34), mask({3, 5}, 35)},
        {{3, 5, 40}},
        [](auto& in, auto& out) {
            o::copy(in[0], out[0]);
            return o::softmax_xent(out[0], in[1], in[2], out[0], 0.7F);
        }
    );
    same(
        "weighted_xent",
        {rnd({3, 5, 40}, 33, -3, 3), ids({3, 5}, 40, 34), rnd({3, 5}, 35, -2, 2)},
        {{3, 5, 40}, {3, 5}, {3, 5}},
        [](auto& in, auto& out) {
            Tensor none;
            o::weighted_xent(in[0], in[1], in[2], out[2], none);
            o::copy(in[0], out[0]);
            o::weighted_xent(out[0], in[1], in[2], out[1], out[0]);
            return 0.0;
        }
    );
    same(
        "bce + binary_accuracy",
        {rnd({40}, 36, 0.01F, 0.99F), mask({40}, 37), mask({40}, 38)},
        {{40}},
        [](auto& in, auto& out) {
            return o::bce(in[0], in[1], in[2], out[0], 1.3F)
                   + 10.0 * o::binary_accuracy(in[0], in[1], in[2]);
        }
    );
    same(
        "fill / copy / scale / scale_by / axpy",
        {rnd({33}, 39), rnd({33}, 40), rnd({1}, 41)},
        {{33}},
        [](auto& in, auto& out) {
            o::copy(in[0], out[0]);
            o::scale(out[0], 0.5F);
            o::scale_by(out[0], in[2]);
            o::axpy(out[0], in[1], -2.0F);
            o::fill(in[0], 3.0F);
            return 0.0;
        }
    );
    same(
        "dot / dot_acc / sum_squares",
        {rnd({1000}, 42), rnd({1000}, 43), rnd({1}, 44)},
        {},
        [](auto& in, auto&) {
            o::dot_acc(in[0], in[1], in[2]);
            o::sum_squares_acc({&in[0], &in[1]}, in[2]);
            return o::dot(in[0], in[1]) + o::sum_squares(in[1]);
        }
    );
    same(
        "adam + sphere project / normalize",
        {rnd({8, 6}, 45), rnd({8, 6}, 46), rnd({8, 6}, 47, 0, 1), rnd({8, 6}, 48, 0, 1)},
        {},
        [](auto& in, auto&) {
            ml::cpu::AdamArgs a{0.01F, 0.9F, 0.999F, 1e-8F, 0.1F, 0.1F, 0.001F};
            o::sphere_project(in[0], in[1], true);
            o::adam_step(in[0], in[1], in[2], in[3], a);
            o::sphere_normalize(in[0], true);
            o::sphere_project(in[0], in[1], false);
            o::sphere_normalize(in[0], false);
            return 0.0;
        }
    );
    same(
        "sphere_adam (cols, rows) + adam_multi",
        {rnd({70, 37}, 49),
         rnd({70, 37}, 50),
         rnd({70, 37}, 51, 0, 1),
         rnd({70, 37}, 52, 0, 1),
         rnd({37, 70}, 53),
         rnd({37, 70}, 54),
         rnd({37, 70}, 55, 0, 1),
         rnd({37, 70}, 56, 0, 1),
         rnd({9, 48}, 57),  // fewer rows than threads
         rnd({9, 48}, 58),
         rnd({9, 48}, 59, 0, 1),
         rnd({9, 48}, 60, 0, 1)},
        {},
        [](auto& in, auto&) {
            ml::cpu::AdamArgs a{0.01F, 0.9F, 0.999F, 1e-8F, 0.0F, 0.1F, 0.001F};
            o::sphere_adam(
                {{&in[0], &in[1], &in[2], &in[3], true},
                 {&in[4], &in[5], &in[6], &in[7], false},
                 {&in[8], &in[9], &in[10], &in[11], true}},
                a
            );
            ml::cpu::AdamArgs b{0.01F, 0.9F, 0.999F, 1e-8F, 0.1F, 0.1F, 0.001F};
            o::adam_multi(
                {{&in[0], &in[1], &in[2], &in[3], true}, {&in[4], &in[5], &in[6], &in[7], false}}, b
            );
            return 0.0;
        }
    );
}

// A small nGPT on a fixed batch: losses on both devices must agree step by step.
class Tiny final : public ml::Model {
public:
    Tiny() : Model("tiny") {
        embed_ = &add_module<ml::Embedding>("embed", 11, 32);
        block_ = &add_module<ml::NGPTBlock>(
            "block", 32, ml::BlockOptions{.ff = 64, .attention = {.heads = 2, .context = 8}}
        );
        out_ = &add_module<ml::Readout>("readout", 32, 11);
    }
    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const Tensor e    = (*embed_)(b.get("x"), ctx);
        const Tensor h    = (*block_)(e, ctx);
        const Tensor l    = (*out_)(h, ctx);
        Tensor       dl   = ctx.ws->take(l.shape());
        const float  loss = ml::ops::softmax_xent(l, b.get("y"), {}, dl);
        Tensor       dh   = ctx.ws->take(h.shape());
        out_->backward(dl, dh, ctx);
        Tensor de = ctx.ws->take(e.shape());
        block_->backward(dh, de, ctx);
        Tensor none;
        embed_->backward(de, none, ctx);
        ml::Logs logs;
        logs.set("loss", loss);
        return logs;
    }

private:
    ml::Embedding* embed_;
    ml::NGPTBlock* block_;
    ml::Readout*   out_;
};

void training_matches() {
    ml::Batch b;
    b.set("x", ids({4, 8}, 11, 50)).set("y", ids({4, 8}, 11, 51));
    std::vector<double> loss[2];
    for (int dev = 0; dev < 2; ++dev) {
        Tiny m;
        m.compile(
            {.device    = dev == 0 ? Device::cpu() : Device::igpu(),
             .optimizer = std::make_shared<ml::Adam>(3e-3F),
             .seed      = 3}
        );
        for (int s = 0; s < 8; ++s) {
            loss[dev].push_back(m.train_on_batch(b).get("loss"));
        }
    }
    double worst = 0;
    for (std::size_t s = 0; s < loss[0].size(); ++s) {
        worst = std::max(worst, std::fabs(loss[0][s] - loss[1][s]) / loss[0][s]);
    }
    std::printf(
        "  tiny nGPT, 8 Adam steps: loss cpu %.5f -> %.5f, igpu %.5f -> %.5f, worst rel diff "
        "%.1e\n",
        loss[0].front(),
        loss[0].back(),
        loss[1].front(),
        loss[1].back(),
        worst
    );
    CHECK(worst < 1e-3);
    CHECK(loss[1].back() < loss[1].front());  // it learns on the GPU
}

}  // namespace

// Ends of workspace blocks that no take reached go back to the arena at reset, the same takes
// land in the same places again, and device_memory_peak sees the most that was in use.
void workspace_shrinks() {
    const Device  gpu = Device::igpu();
    ml::Workspace ws(gpu);
    ml::reset_device_memory_peak(gpu);
    const std::size_t          before = ml::device_memory_used(gpu);
    std::vector<std::uint32_t> first;
    for (int i = 0; i < 4; ++i) {  // 0.7 MB: a second one never fits a 1 MB block
        first.push_back(ws.take({180000}).arena_offset());
    }
    const ml::Tensor  alive = ws.take({10});  // blocks still in use: no merge
    const std::size_t grown = ml::device_memory_used(gpu);
    CHECK(ml::device_memory_peak(gpu) >= grown);
    ws.reset();
    CHECK(ml::device_memory_used(gpu) < grown);  // the unused ends went back
    for (int i = 0; i < 4; ++i) {
        CHECK(ws.take({180000}).arena_offset() == first[static_cast<std::size_t>(i)]);
    }
    CHECK(ml::device_memory_used(gpu) > before);
    CHECK(alive.defined());
}

int main() {
    if (!ml::device_available(Device::igpu())) {
        std::printf("test_igpu: no iGPU available, skipped\n");
        return 0;
    }
    ops_match();
    training_matches();
    workspace_shrinks();
    TEST_MAIN_END();
}
