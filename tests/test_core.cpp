// Tensor, workspace, kernels, config, optimizer.

#include <algorithm>
#include <cstring>
#include <vector>

#include "check.hpp"
#include "ml/ml.hpp"

namespace {

void test_tensor() {
    ml::Tensor t = ml::Tensor::zeros({4, 3});
    for (int i = 0; i < 12; ++i) {
        t.f32()[i] = static_cast<float>(i);
    }
    const ml::Tensor r = t.slice_rows(1, 3);
    CHECK(r.shape() == ml::Shape({2, 3}));
    CHECK(r.f32()[0] == 3.0F);
    CHECK(t.view({12}).numel() == 12);
    const ml::Tensor c = t.clone();
    t.f32()[0]         = 99;
    CHECK(c.f32()[0] == 0.0F);
    bool threw = false;
    try {
        (void)t.i32();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

void test_workspace() {
    ml::Workspace ws;
    ml::Tensor    a = ws.take({1000, 1000});  // 4 MB > first block
    ml::Tensor    b = ws.take({10});
    a.f32()[0]      = 1;
    b.f32()[0]      = 2;
    CHECK(a.f32()[0] == 1.0F);  // earlier views stay valid when a block is added
    const std::size_t peak = ws.peak();
    ws.reset();
    ws.take({1000, 1000});
    ws.take({10});
    CHECK(ws.peak() == peak);  // steady state: same footprint
}

// mark / rewind give the memory back; after reset the same takes land in the same places, even
// with tensors of the last step still alive (layers keep what their backward needs).
void test_workspace_rewind() {
    ml::Workspace             ws;
    const ml::Tensor          kept = ws.take({1000});
    const ml::Workspace::Mark m    = ws.mark();
    const ml::Tensor          a    = ws.take({500});
    ws.rewind(m);
    const ml::Tensor b = ws.take({500});
    CHECK(a.raw() == b.raw());        // the rewound memory is taken again
    CHECK(ws.peak() == 4032 + 2048);  // the rewound take counts once
    std::vector<const std::byte*> first;
    for (int i = 0; i < 6; ++i) {
        first.push_back(ws.take({300000}).raw());  // 1.2 MB each: several blocks
    }
    const ml::Tensor alive = ws.take({10});  // a view of the last block stays alive
    ws.reset();
    (void)ws.take({1000});
    (void)ws.take({500});
    for (int i = 0; i < 6; ++i) {
        CHECK(ws.take({300000}).raw() == first[static_cast<std::size_t>(i)]);
    }
    CHECK(alive.raw() != nullptr);
}

void test_gemm() {
    ml::Rng   rng(3);
    const int m = 5, n = 7, k = 4;
    for (int ta = 0; ta < 2; ++ta) {
        for (int tb = 0; tb < 2; ++tb) {
            std::vector<float> a(m * k), b(k * n), c(m * n, 1.0F), ref(m * n, 1.0F);
            for (float& v : a) {
                v = static_cast<float>(rng.normal());
            }
            for (float& v : b) {
                v = static_cast<float>(rng.normal());
            }
            const float* A = a.data();
            const float* B = b.data();
            const float* C = c.data();
            float*       R = ref.data();
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    float s = 0;
                    for (int p = 0; p < k; ++p) {
                        const float av = ta ? A[p * m + i] : A[i * k + p];
                        const float bv = tb ? B[j * k + p] : B[p * n + j];
                        s += av * bv;
                    }
                    R[i * n + j] += s;  // acc = true
                }
            }
            ml::cpu::gemm(a.data(), b.data(), c.data(), m, n, k, ta != 0, tb != 0, true);
            for (int i = 0; i < m * n; ++i) {
                CHECK_NEAR(C[i], R[i], 1e-5);
            }
        }
    }
}

void test_config() {
    ml::Config c = ml::Config::parse(R"(
        # comment
        top = 3
        [train]
        lr = 1e-3   # trailing comment
        name = "a # not a comment"
        on = true
    )");
    CHECK(c.get<int>("top") == 3);
    CHECK_NEAR(c.get<double>("train.lr"), 1e-3, 1e-12);
    CHECK(c.get<std::string>("train.name") == "a # not a comment");
    CHECK(c.get<bool>("train.on"));
    CHECK(c.get<int>("train.epochs", 7) == 7);
    c.check_unused();  // all read
    c.set("train.lrr", "1");
    bool threw = false;
    try {
        c.check_unused();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);                                             // typo detected
    CHECK(c.dump().find("epochs = 7") != std::string::npos);  // defaults are recorded
}

void test_schedule() {
    const ml::CosineRestarts s(
        {.peak_lr    = 1.0F,
         .min_lr     = 0.0F,
         .warmup     = 10,
         .cycle      = 100,
         .cycle_mult = 1.0F,
         .peak_decay = 0.5F}
    );
    CHECK_NEAR(s.at(9), 1.0, 1e-6);    // end of warmup
    CHECK_NEAR(s.at(60), 0.5, 1e-6);   // half a cycle
    CHECK_NEAR(s.at(110), 0.5, 1e-6);  // restart at the decayed peak
}

void test_sphere_adam() {
    ml::Parameter p;
    p.name     = "w";
    p.shape    = {8, 4};
    p.manifold = ml::Manifold::SphereCols;
    p.value    = ml::Tensor::empty(p.shape);
    p.grad     = ml::Tensor::empty(p.shape);
    ml::Rng rng(5);
    for (int i = 0; i < 32; ++i) {
        p.value.f32()[i] = static_cast<float>(rng.normal());
    }
    ml::cpu::sphere_normalize(p.value.f32(), 8, 4, true);
    ml::Adam adam(0.1F);
    adam.bind({&p});
    for (int s = 0; s < 20; ++s) {
        for (int i = 0; i < 32; ++i) {
            p.grad.f32()[i] = static_cast<float>(rng.normal());
        }
        adam.step();
    }
    for (int j = 0; j < 4; ++j) {
        double norm = 0;
        for (int i = 0; i < 8; ++i) {
            norm += static_cast<double>(p.value.f32()[i * 4 + j]) * p.value.f32()[i * 4 + j];
        }
        CHECK_NEAR(norm, 1.0, 1e-5);  // still on the sphere
    }
    CHECK(adam.steps() == 20);
}

// An optimizer bound a second time (a model compiled again) must forget the first parameters.
void test_muon_rebind() {
    const auto weight = [](std::int64_t rows, std::int64_t cols) {
        ml::Parameter p;
        p.name  = "w";
        p.shape = {rows, cols};
        p.decay = true;
        p.value = ml::Tensor::zeros(p.shape);
        p.grad  = ml::Tensor::zeros(p.shape);
        ml::ops::fill(p.grad, 1.0F);
        return p;
    };
    ml::Parameter first = weight(8, 24), second = weight(16, 4);
    ml::Adam      opt(0.01F, ml::AdamConfig{.muon = true});
    opt.bind({&first});
    opt.step();
    const float before = first.value.f32()[0];
    opt.bind({&second});
    CHECK(std::abs(opt.step() - 8.0F) < 1e-5F);  // the gradient norm of `second`
    CHECK(second.value.f32()[0] != 0.0F);
    CHECK(first.value.f32()[0] == before);
}

// Muon: one step from zero momentum moves W by lr * 0.2 sqrt(max(r, c)) * O with O close to
// orthogonal (Newton-Schulz quintic: singular values roughly in [0.7, 1.2]). Wide and tall shapes.
void test_muon() {
    for (const auto& [r, c] : {std::pair{8, 24}, std::pair{24, 8}}) {
        ml::Parameter p;
        p.name  = "blocks.0.w";
        p.shape = {r, c};
        p.decay = true;
        p.value = ml::Tensor::zeros(p.shape);
        p.grad  = ml::Tensor::empty(p.shape);
        ml::Rng rng(9);
        for (int i = 0; i < r * c; ++i) {
            p.grad.f32()[i] = static_cast<float>(rng.normal());
        }
        const float lr = 0.01F;
        ml::Adam    opt(lr, ml::AdamConfig{.muon = true});
        opt.bind({&p});
        opt.step();
        const float scale = lr * 0.2F * std::sqrt(static_cast<float>(std::max(r, c)));
        // G = O O^T over the smaller dimension
        const int k       = std::min(r, c);
        double    diag_lo = 1e9, diag_hi = 0, off = 0;
        for (int a = 0; a < k; ++a) {
            for (int b = 0; b < k; ++b) {
                double g = 0;
                for (int t = 0; t < std::max(r, c); ++t) {
                    const int   ia = r <= c ? a * c + t : t * c + a;
                    const int   ib = r <= c ? b * c + t : t * c + b;
                    const float oa = -p.value.f32()[ia] / scale, ob = -p.value.f32()[ib] / scale;
                    g += static_cast<double>(oa) * ob;
                }
                if (a == b) {
                    diag_lo = std::min(diag_lo, std::sqrt(g));
                    diag_hi = std::max(diag_hi, std::sqrt(g));
                } else {
                    off = std::max(off, std::abs(g));
                }
            }
        }
        std::printf(
            "  muon %dx%d: row norms of O in [%.2f, %.2f], max off-diagonal %.3f\n",
            r,
            c,
            diag_lo,
            diag_hi,
            off
        );
        CHECK(diag_lo > 0.5 && diag_hi < 1.3);
        CHECK(off < 0.35);
        double gsum = 0;
        for (int i = 0; i < r * c; ++i) {
            gsum += std::abs(p.grad.f32()[i]);
        }
        CHECK(gsum == 0.0);  // gradient zeroed
    }
}

}  // namespace

int main() {
    test_tensor();
    test_workspace();
    test_workspace_rewind();
    test_gemm();
    test_config();
    test_schedule();
    test_sphere_adam();
    test_muon();
    test_muon_rebind();
    TEST_MAIN_END();
}
