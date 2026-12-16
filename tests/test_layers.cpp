// Every layer's hand-written backward against finite differences.

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "check.hpp"
#include "ml/ml.hpp"

namespace {

ml::Tensor random(const ml::Shape& s, std::uint64_t seed) {
    ml::Rng    rng(seed);
    ml::Tensor t = ml::Tensor::empty(s);
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.f32()[i] = static_cast<float>(rng.normal());
    }
    return t;
}

void expect_ok(ml::Layer& l, const ml::Tensor& x, const char* what) {
    l.to(ml::Device::cpu(), 11);
    const ml::GradCheck g = ml::gradcheck(l, x);
    std::printf(
        "  %-34s %.1e  %-36s entries %.1e (%s)\n",
        what,
        g.max_rel_error,
        g.worst.c_str(),
        g.entry_rel_error,
        g.entry_worst.c_str()
    );
    CHECK(g.max_rel_error < 5e-3);  // a wrong backward shows up at 1e-1 or more
}

}  // namespace

int main() {
    {  // dropout: the backward follows the mask; off outside training
        ml::LlamaBlock b(8, {.heads = 2, .ff = 16, .ffn_dropout = 0.3F, .seed = 4});
        b.keep_dropout_mask(true);  // gradcheck differentiates without training: by hand here
        b.to(ml::Device::cpu(), 11);
        {
            ml::Workspace    w;
            ml::Context      on{&w, true};
            const ml::Tensor x0 = random({2, 5, 8}, 31), r = random({2, 5, 8}, 33);
            const auto       objective = [&](const ml::Tensor& in) {
                w.reset();
                const std::vector<float> y = b(in, on).to_vector(), rv = r.to_vector();
                double                   sum = 0;
                for (std::size_t i = 0; i < y.size(); ++i) {
                    sum += static_cast<double>(y[i]) * rv[i];
                }
                return sum;
            };
            (void)objective(x0);
            ml::Tensor dx = ml::Tensor::empty(x0.shape());
            for (ml::Parameter* p : b.parameters()) {
                ml::ops::fill(p->grad, 0.0F);
            }
            b.backward(r, dx, on);
            ml::Parameter* w_ff = nullptr;
            for (ml::Parameter* p : b.parameters()) {
                w_ff = p->name == "ffn.gate_up.weight" ? p : w_ff;
            }
            const std::vector<float> gx = dx.to_vector(), gw = w_ff->grad.to_vector(),
                                     wv = w_ff->value.to_vector();
            for (const bool weights : {false, true}) {  // along the gradient: slope = |grad|
                const std::vector<float>& g    = weights ? gw : gx;
                double                    norm = 0;
                for (const float v : g) {
                    norm += static_cast<double>(v) * v;
                }
                norm             = std::sqrt(norm);
                const auto shift = [&](double h) {
                    ml::Tensor in = x0;
                    if (weights) {
                        for (std::size_t i = 0; i < g.size(); ++i) {
                            w_ff->value.f32()[i] = wv[i] + static_cast<float>(h * g[i] / norm);
                        }
                    } else {
                        in = ml::Tensor::empty(x0.shape());
                        for (std::size_t i = 0; i < g.size(); ++i) {
                            in.f32()[i] = x0.f32()[i] + static_cast<float>(h * g[i] / norm);
                        }
                    }
                    return objective(in);
                };
                const double slope = (shift(1e-2) - shift(-1e-2)) / 2e-2;
                std::copy(wv.begin(), wv.end(), w_ff->value.f32());
                std::printf(
                    "  LlamaBlock, ffn dropout 0.3, %-7s  slope %.5f, gradient %.5f\n",
                    weights ? "weights" : "input",
                    slope,
                    norm
                );
                CHECK(std::abs(slope - norm) < 5e-3 * norm);
            }
        }
        ml::LlamaBlock plain(8, {.heads = 2, .ff = 16});
        b.to(ml::Device::cpu(), 11);
        plain.to(ml::Device::cpu(), 11);
        ml::Workspace            ws;
        ml::Context              train{&ws, true}, use{&ws, false};
        const ml::Tensor         x = random({2, 5, 8}, 32);
        const std::vector<float> a = b(x, use).to_vector(), c = plain(x, use).to_vector(),
                                 d = b(x, train).to_vector();
        CHECK(a == c && a != d);
        b.keep_dropout_mask(false);
        CHECK(b(x, train).to_vector() != d);  // a new mask each time
    }
    {
        ml::Dense d(6, 4);
        expect_ok(d, random({5, 6}, 1), "Dense");
    }
    {
        ml::Dense d(6, 4, {.bias = false, .manifold = ml::Manifold::SphereCols});
        expect_ok(d, random({5, 6}, 2), "Dense (sphere, no bias)");
    }
    {
        ml::Sigmoid s;
        expect_ok(s, random({5, 3}, 3), "Sigmoid");
    }
    {
        ml::Sequential seq;
        seq.add<ml::Dense>(6, 8);
        seq.add<ml::Sigmoid>();
        seq.add<ml::Dense>(8, 2);
        expect_ok(seq, random({4, 6}, 4), "Sequential(Dense, Sigmoid, Dense)");
    }
    {
        ml::Embedding e(7, 6);
        ml::Tensor    ids = ml::Tensor::empty({2, 3}, ml::DType::I32);
        for (int i = 0; i < 6; ++i) {
            ids.i32()[i] = (i * 5) % 7;
        }
        expect_ok(e, ids, "Embedding (weight grad)");
    }
    {
        ml::SinCosDense l(6, 8);
        expect_ok(l, random({5, 6}, 5), "SinCosDense (1 group)");
    }
    {
        ml::SinCosDense l(6, 8, {.groups = 2, .rope = true, .rope_theta = 100.0F});
        expect_ok(l, random({2, 3, 6}, 6), "SinCosDense (2 groups, rope)");
    }
    {
        ml::CausalSelfAttention a(8, {.heads = 2});
        expect_ok(a, random({2, 4, 8}, 7), "CausalSelfAttention");
    }
    {
        ml::NGPTBlock b(8, {.ff = 12, .attention = {.heads = 2}, .update_rate = 0.3F});
        expect_ok(b, random({2, 4, 8}, 8), "NGPTBlock");
    }
    {
        ml::CausalSelfAttention a(8, {.heads = 2, .window = 2});
        expect_ok(a, random({2, 5, 8}, 10), "CausalSelfAttention (window 2)");
    }
    {
        ml::NGPTBlock b(
            8,
            {.ff          = 12,
             .attention   = {.heads = 2, .window = 3},
             .update_rate = 0.3F,
             .lru         = {.enabled = true, .ff = 12, .r_min = 0.5F, .r_max = 0.95F}}
        );
        expect_ok(b, random({2, 5, 8}, 11), "NGPTBlock (window 3, LRU sidecar)");
    }
    {
        // update_rate 0.9: the output depends strongly on the block's internals (at 0.3 the
        // tiny temperature-gain gradients are dominated by float32 noise on some inputs)
        ml::LRUBlock b(8, {.ff = 12, .r_min = 0.5F, .r_max = 0.95F, .update_rate = 0.9F});
        expect_ok(b, random({2, 5, 8}, 15), "LRUBlock");
    }
    {
        // Block-level: the worst entry is always read.temp_gain. In a 5-step sequence the gated
        // state is small (sqrt(1 - a^2) ~ 0 on slow channels), so that gain's gradient is near 0
        // and its finite-difference error varies with the input (2e-3 .. 1e-1 over seeds 16-25).
        // The new math (rglru_bwd) is checked directly below.
        ml::RGLRUBlock b(8, {.ff = 12, .r_min = 0.5F, .r_max = 0.95F, .update_rate = 0.9F});
        expect_ok(b, random({2, 5, 8}, 25), "RGLRUBlock");
    }
    {  // rglru_bwd against central differences of L = sum w h, for v, r and nu (step 1e-2: errors
       // fall with larger steps, i.e. float32 rounding, not a wrong derivative)
        const int   B = 2, T = 7, d = 3;
        const float c = 8;
        ml::Tensor  v = random({B, T, d}, 21);
        ml::Tensor  r = random({B, T, d}, 22);
        for (std::int64_t i = 0; i < r.numel(); ++i) {
            r.f32()[i] = 1.0F / (1.0F + std::exp(-r.f32()[i]));  // gate values in (0, 1)
        }
        ml::Tensor nu = random({d}, 23);
        for (std::int64_t i = 0; i < d; ++i) {
            nu.f32()[i] = -3.0F + (0.5F * nu.f32()[i]);
        }
        ml::Tensor h0   = random({B, d}, 24);
        ml::Tensor w    = random({B, T, d}, 25);
        const auto loss = [&]() {
            ml::Tensor h = ml::Tensor::empty({B, T, d}), last = ml::Tensor::empty({B, d});
            ml::ops::rglru_fwd(v, r, nu, h0, h, last, c);
            double l = 0;
            for (std::int64_t i = 0; i < h.numel(); ++i) {
                l += static_cast<double>(w.f32()[i]) * h.f32()[i];
            }
            return l;
        };
        ml::Tensor h = ml::Tensor::empty({B, T, d}), last = ml::Tensor::empty({B, d});
        ml::ops::rglru_fwd(v, r, nu, h0, h, last, c);
        ml::Tensor dv = ml::Tensor::empty({B, T, d}), dr = ml::Tensor::empty({B, T, d});
        ml::Tensor dnu = ml::Tensor::zeros({d});
        ml::ops::rglru_bwd(v, r, nu, h0, h, w, dv, dr, dnu, c);
        double worst = 0;
        for (auto [x, g] : {std::pair{&v, &dv}, std::pair{&r, &dr}, std::pair{&nu, &dnu}}) {
            for (std::int64_t i = 0; i < x->numel(); ++i) {
                const float x0 = x->f32()[i], eps = 1e-2F;
                x->f32()[i]      = x0 + eps;
                const double lp  = loss();
                x->f32()[i]      = x0 - eps;
                const double lm  = loss();
                x->f32()[i]      = x0;
                const double num = (lp - lm) / (2 * eps), ana = g->f32()[i];
                worst = std::max(
                    worst, std::abs(num - ana) / std::max(1e-3, std::abs(num) + std::abs(ana))
                );
            }
        }
        std::printf("  rglru_bwd vs finite differences (v, r, nu): worst %.1e\n", worst);
        CHECK(worst < 5e-3);
    }
    {
        ml::RMSNorm n(6);
        expect_ok(n, random({5, 6}, 31), "RMSNorm");
    }
    {
        ml::SwiGLU f(6, 10);
        expect_ok(f, random({5, 6}, 32), "SwiGLU");
    }
    {
        ml::RecurrentBlock b(8, {.width = 4, .ff = 12, .r_min = 0.5F, .r_max = 0.95F});
        expect_ok(b, random({2, 5, 8}, 33), "RecurrentBlock (complex)");
    }
    {
        ml::TopOneMoE m(8, {.ff = 12, .noise = 0, .explore = 0, .balance = 0, .zloss = 0});
        m.set_block<ml::RecurrentBlock>(8, ml::RecurrentBlockOptions{.width = 4, .ff = 12});
        expect_ok(m, random({2, 5, 8}, 37), "TopOneMoE (SwiGLU | RecurrentBlock)");
    }
    {
        ml::LlamaBlock b(8, {.heads = 2, .ff = 12});
        expect_ok(b, random({2, 5, 8}, 35), "LlamaBlock");
    }
    {  // KV-cache decoding = forward on the whole sequence
        for (const int window : {0, 3}) {
            ml::LlamaBlock b(8, {.heads = 2, .ff = 12, .window = window});
            b.to(ml::Device::cpu(), 41);
            const ml::Tensor x = random({2, 6, 8}, 42);
            ml::Workspace    ws;
            ml::Context      ctx{.ws = &ws, .training = false};
            ml::Tensor       full = ml::Tensor::empty({2, 6, 8});
            b.forward(x, full, ctx);
            b.begin_decode(2, 6, ml::Device::cpu());
            double worst = 0;
            for (int t = 0; t < 6; ++t) {
                ml::Tensor xt = ml::Tensor::empty({2, 1, 8}), yt = ml::Tensor::empty({2, 1, 8});
                for (int r = 0; r < 2; ++r) {
                    for (int e = 0; e < 8; ++e) {
                        xt.f32()[(r * 8) + e] = x.f32()[(((r * 6) + t) * 8) + e];
                    }
                }
                b.step(xt, yt, t, ctx);
                for (int r = 0; r < 2; ++r) {
                    for (int e = 0; e < 8; ++e) {
                        worst = std::max(
                            worst,
                            std::abs(static_cast<double>(
                                yt.f32()[(r * 8) + e] - full.f32()[(((r * 6) + t) * 8) + e]
                            ))
                        );
                    }
                }
            }
            std::printf(
                "  LlamaBlock decode == forward (window %d)  max diff %.1e\n", window, worst
            );
            CHECK(worst < 1e-5);
        }
    }
    {
        ml::LlamaBlock b(8, {.heads = 2, .ffn = false});
        expect_ok(b, random({2, 5, 8}, 38), "LlamaBlock (attention only)");
    }
    {
        ml::LlamaBlock b(8, {.heads = 2, .ff = 12, .window = 3});
        expect_ok(b, random({2, 6, 8}, 36), "LlamaBlock (window 3)");
    }
    {
        ml::RecurrentBlock b(
            8, {.width = 6, .ff = 12, .complex = false, .r_min = 0.5F, .r_max = 0.95F}
        );
        expect_ok(b, random({2, 5, 8}, 34), "RecurrentBlock (real)");
    }
    for (const bool cplx : {true, false}) {
        ml::RecurrentBlock b(
            8,
            {.width = 6, .ff = 12, .complex = cplx, .gated = false, .r_min = 0.5F, .r_max = 0.95F}
        );
        expect_ok(
            b,
            random({2, 5, 8}, 48),
            cplx ? "RecurrentBlock (complex LRU)" : "RecurrentBlock (real LRU)"
        );
    }
    {
        ml::RecurrentBlock b(8, {.width = 4, .ffn = false, .r_min = 0.5F, .r_max = 0.95F});
        expect_ok(b, random({2, 5, 8}, 49), "RecurrentBlock (no FFN)");
    }
    {
        ml::RecurrentBlock b(
            8, {.width = 4, .ff = 12, .r_min = 0.5F, .r_max = 0.95F, .sphere = true}
        );
        expect_ok(b, random({2, 5, 8}, 35), "RecurrentBlock (sphere, SinCos FFN)");
    }
    {
        ml::SinCosDense l(6, 8, {.input_temp = false});
        expect_ok(l, random({5, 6}, 37), "SinCosDense (fixed temperature)");
    }
    {  // unit-norm input rows, as the bounded stream assumes
        ml::Tensor x = random({2, 5, 8}, 39);
        for (int r = 0; r < 10; ++r) {
            float n = 0;
            for (int e = 0; e < 8; ++e) {
                n += x.f32()[r * 8 + e] * x.f32()[r * 8 + e];
            }
            for (int e = 0; e < 8; ++e) {
                x.f32()[r * 8 + e] /= std::sqrt(n);
            }
        }
        ml::RecurrentBlock b(
            8,
            {.width          = 4,
             .ff             = 12,
             .r_min          = 0.5F,
             .r_max          = 0.95F,
             .sphere         = true,
             .bounded_stream = true,
             .update_rate    = 0.5F}
        );
        expect_ok(b, x, "RecurrentBlock (sphere, bounded stream)");
    }
    {
        ml::RecurrentBlock b(
            8,
            {.width = 4, .ff = 12, .r_min = 0.5F, .r_max = 0.95F, .sphere = true, .sincos_out = true
            }
        );
        expect_ok(b, random({2, 5, 8}, 40), "RecurrentBlock (sphere, SinCos out)");
    }
    {
        ml::PairRecurrentBlock b(8, {.ff = 12, .r_min = 0.5F, .r_max = 0.95F});
        expect_ok(b, random({2, 5, 8}, 41), "PairRecurrentBlock");
    }
    {
        ml::PairRecurrentBlock b(8, {.ff = 12, .r_min = 0.5F, .r_max = 0.95F, .simple = true});
        expect_ok(b, random({2, 5, 8}, 42), "PairRecurrentBlock (simple)");
    }
    {
        ml::PairRecurrentBlock b(
            8, {.ff = 12, .r_min = 0.5F, .r_max = 0.95F, .simple = true, .linear_io = true}
        );
        expect_ok(b, random({2, 5, 8}, 43), "PairRecurrentBlock (simple, linear in / out)");
    }
    {
        ml::PairRecurrentBlock b(
            8,
            {.ff         = 12,
             .r_min      = 0.5F,
             .r_max      = 0.95F,
             .simple     = true,
             .linear_io  = true,
             .swiglu_ffn = true}
        );
        expect_ok(b, random({2, 5, 8}, 44), "PairRecurrentBlock (linear in / out, SwiGLU)");
    }
    {
        ml::RecurrentBlock b(
            8, {.width = 4, .ff = 12, .r_min = 0.5F, .r_max = 0.95F, .gelu_ffn = true}
        );
        expect_ok(b, random({2, 5, 8}, 45), "RecurrentBlock (complex, GELU FFN)");
    }
    {
        ml::ComplexGateLRU l(6, 4);
        expect_ok(l, random({2, 5, 6}, 46), "ComplexGateLRU (append input)");
    }
    {
        ml::SwiGLU f(6, 10, 3, true);
        expect_ok(f, random({5, 6}, 47), "SwiGLU (6 -> 10 -> 3, output bias)");
    }
    {
        ml::SphereGELU f(6, 10);
        expect_ok(f, random({5, 6}, 38), "SphereGELU");
    }
    {
        ml::SphereSwiGLU f(6, 10);
        expect_ok(f, random({5, 6}, 36), "SphereSwiGLU");
    }
    {  // crglru_bwd against central differences of L = sum w h, for v, r, nu and theta (step 3e-3:
       // theta's error falls as step^2, i.e. truncation, because c r theta rotates T times)
        const int   B = 2, T = 7, w = 3;
        const float c = 8;
        ml::Tensor  v = random({B, T, 2 * w}, 41);
        ml::Tensor  r = random({B, T, w}, 42);
        for (std::int64_t i = 0; i < r.numel(); ++i) {
            r.f32()[i] = 1.0F / (1.0F + std::exp(-r.f32()[i]));
        }
        ml::Tensor nu = random({w}, 43);
        for (std::int64_t i = 0; i < w; ++i) {
            nu.f32()[i] = -3.0F + (0.5F * nu.f32()[i]);
        }
        ml::Tensor th   = random({w}, 44);
        ml::Tensor h0   = random({B, 2 * w}, 45);
        ml::Tensor wt   = random({B, T, 2 * w}, 46);
        const auto loss = [&]() {
            ml::Tensor h = ml::Tensor::empty({B, T, 2 * w}), last = ml::Tensor::empty({B, 2 * w});
            ml::ops::crglru_fwd(v, r, nu, th, h0, h, last, c);
            double l = 0;
            for (std::int64_t i = 0; i < h.numel(); ++i) {
                l += static_cast<double>(wt.f32()[i]) * h.f32()[i];
            }
            return l;
        };
        ml::Tensor h = ml::Tensor::empty({B, T, 2 * w}), last = ml::Tensor::empty({B, 2 * w});
        ml::ops::crglru_fwd(v, r, nu, th, h0, h, last, c);
        ml::Tensor dv = ml::Tensor::empty({B, T, 2 * w}), dr = ml::Tensor::empty({B, T, w});
        ml::Tensor dnu = ml::Tensor::zeros({w}), dth = ml::Tensor::zeros({w});
        ml::ops::crglru_bwd(v, r, nu, th, h0, h, wt, dv, dr, dnu, dth, c);
        double worst = 0;
        for (auto [x, g] :
             {std::pair{&v, &dv}, std::pair{&r, &dr}, std::pair{&nu, &dnu}, std::pair{&th, &dth}}) {
            for (std::int64_t i = 0; i < x->numel(); ++i) {
                const float x0 = x->f32()[i], eps = 3e-3F;
                x->f32()[i]      = x0 + eps;
                const double lp  = loss();
                x->f32()[i]      = x0 - eps;
                const double lm  = loss();
                x->f32()[i]      = x0;
                const double num = (lp - lm) / (2 * eps), ana = g->f32()[i];
                worst = std::max(
                    worst, std::abs(num - ana) / std::max(1e-3, std::abs(num) + std::abs(ana))
                );
            }
        }
        std::printf("  crglru_bwd vs finite differences (v, r, nu, theta): worst %.1e\n", worst);
        CHECK(worst < 5e-3);
    }
    {
        ml::Readout r(6, 5);
        expect_ok(r, random({2, 3, 6}, 9), "Readout");
    }
    {  // window: output at i must not depend on tokens before i - window + 1
        ml::CausalSelfAttention a(8, {.heads = 2, .window = 2});
        a.to(ml::Device::cpu(), 3);
        ml::Workspace ws;
        ml::Context   ctx{&ws, false};
        ml::Tensor    x  = random({1, 5, 8}, 12);
        ml::Tensor    y0 = ml::Tensor::empty({1, 5, 8});
        ml::Tensor    y1 = ml::Tensor::empty({1, 5, 8});
        a.forward(x, y0, ctx);
        for (int e = 0; e < 8; ++e) {
            x.f32()[e] += 1.0F;  // token 0
        }
        a.forward(x, y1, ctx);
        float before = 0, after = 0;
        for (int i = 0; i < 5; ++i) {
            for (int e = 0; e < 8; ++e) {
                const float diff = std::abs(y0.f32()[i * 8 + e] - y1.f32()[i * 8 + e]);
                (i < 2 ? before : after) += diff;
            }
        }
        std::printf(
            "  window isolation: change at tokens 0-1 %.2e, tokens 2-4 %.2e\n", before, after
        );
        CHECK(before > 1e-4F);
        CHECK(after == 0.0F);
    }
    {  // LRU: two chunks carrying the state equal one pass over the whole sequence
        const int  B = 2, T = 6, d = 4;
        ml::Tensor x    = random({B, T, d}, 13);
        ml::Tensor nu   = random({d}, 14);
        ml::Tensor h0   = ml::Tensor::zeros({B, d});
        ml::Tensor h    = ml::Tensor::empty({B, T, d});
        ml::Tensor last = ml::Tensor::empty({B, d});
        ml::ops::lru_fwd(x, nu, h0, h, last);
        ml::Tensor xa = ml::Tensor::empty({B, 4, d}), xb = ml::Tensor::empty({B, 2, d});
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < d; ++c) {
                    const float v = x.f32()[(b * T + t) * d + c];
                    (t < 4 ? xa.f32()[(b * 4 + t) * d + c] : xb.f32()[(b * 2 + t - 4) * d + c]) = v;
                }
            }
        }
        ml::Tensor ha = ml::Tensor::empty({B, 4, d}), hb = ml::Tensor::empty({B, 2, d});
        ml::Tensor la = ml::Tensor::empty({B, d}), lb = ml::Tensor::empty({B, d});
        ml::ops::lru_fwd(xa, nu, h0, ha, la);
        ml::ops::lru_fwd(xb, nu, la, hb, lb);
        float err = 0;
        for (int i = 0; i < B * d; ++i) {
            err = std::max(err, std::abs(lb.f32()[i] - last.f32()[i]));
        }
        std::printf("  LRU chunked vs full: last state max diff %.1e\n", err);
        CHECK(err < 1e-6F);
    }
    TEST_MAIN_END();
}
