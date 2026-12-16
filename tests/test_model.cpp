// Model end to end: logistic regression learns, checkpoints round-trip bit-identically, and
// a resumed run matches an uninterrupted one exactly.

#include <algorithm>
#include <cstring>
#include <filesystem>

#include "check.hpp"
#include "ml/ml.hpp"

namespace {

class LogReg final : public ml::Model {
public:
    explicit LogReg(int d) : Model("logreg") {
        dense_ = &add_module<ml::Dense>("dense", d, 1);
        sig_   = &add_module<ml::Sigmoid>("sigmoid");
    }
    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor z  = (*dense_)(b.get("x"), ctx);
        const ml::Tensor p  = (*sig_)(z, ctx);
        ml::Tensor       dp = ctx.ws->take(p.shape());
        ml::Logs         l;
        l.set("loss", ml::ops::bce(p, b.get("y"), {}, dp));
        l.set("acc", ml::ops::binary_accuracy(p, b.get("y")));
        ml::Tensor dz = ctx.ws->take(z.shape());
        sig_->backward(dp, dz, ctx);
        ml::Tensor none;
        dense_->backward(dz, none, ctx);
        return l;
    }
    ml::Logs test_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor p  = (*sig_)((*dense_)(b.get("x"), ctx), ctx);
        ml::Tensor       dp = ctx.ws->take(p.shape());
        ml::Logs         l;
        l.set("loss", ml::ops::bce(p, b.get("y"), {}, dp));
        l.set("acc", ml::ops::binary_accuracy(p, b.get("y")));
        return l;
    }

private:
    ml::Dense*   dense_ = nullptr;
    ml::Sigmoid* sig_   = nullptr;
};

struct Data {
    ml::Tensor x, y;
};

Data make(std::int64_t n, int d) {
    ml::Rng rng(9);
    Data    out{ml::Tensor::empty({n, d}), ml::Tensor::empty({n, 1})};
    for (std::int64_t i = 0; i < n; ++i) {
        double s = 0.3 * rng.normal();
        for (int j = 0; j < d; ++j) {
            const auto v           = static_cast<float>(rng.normal());
            out.x.f32()[i * d + j] = v;
            s += v * (j % 2 ? 1.0 : -0.5);
        }
        out.y.f32()[i] = s > 0 ? 1.0F : 0.0F;
    }
    return out;
}

std::vector<float> all_weights(LogReg& m) {
    std::vector<float> w;
    for (const ml::Parameter* p : m.parameters()) {
        const auto v = p->value.to_vector();
        w.insert(w.end(), v.begin(), v.end());
    }
    return w;
}

void test_learns() {
    const Data       d = make(4096, 8);
    ml::ArrayDataset ds({{"x", d.x}, {"y", d.y}}, 128, true, 1);
    LogReg           m(8);
    m.compile({.optimizer = std::make_shared<ml::Adam>(0.05F)});
    ml::ArrayDataset val(
        {{"x", d.x.slice_rows(0, 512)}, {"y", d.y.slice_rows(0, 512)}}, 128, false
    );
    const ml::History h = m.fit(
        ds, {.epochs = 5, .callbacks = {std::make_shared<ml::Callback>()}, .validation = &val}
    );
    CHECK(h.epochs.back().has("val_acc") && h.epochs.back().get("val_acc") > 0.9);
    std::printf(
        "  logreg: loss %.4f -> %.4f, acc %.4f\n",
        h.epochs.front().get("loss"),
        h.epochs.back().get("loss"),
        h.epochs.back().get("acc")
    );
    CHECK(h.epochs.back().get("loss") < h.epochs.front().get("loss"));
    CHECK(h.epochs.back().get("acc") > 0.9);
    CHECK(m.epoch() == 5);
}

void test_safetensors_roundtrip() {
    ml::TensorFile f;
    f.tensors.emplace_back("a", ml::Tensor::from(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3}));
    ml::Tensor i = ml::Tensor::empty({3}, ml::DType::I32);
    i.i32()[0] = -1, i.i32()[1] = 7, i.i32()[2] = 1 << 30;
    f.tensors.emplace_back("b.idx", i);
    f.metadata             = {{"step", "12"}, {"note", "quote \" backslash \\"}};
    const std::string path = "test_roundtrip.safetensors";
    ml::save_safetensors(path, f);
    const ml::TensorFile g = ml::load_safetensors(path);
    CHECK(g.tensors.size() == 2);
    CHECK(g.find("a") && g.find("a")->shape() == ml::Shape({2, 3}));
    CHECK(g.find("a") && std::memcmp(g.find("a")->raw(), f.tensors[0].second.raw(), 24) == 0);
    CHECK(g.find("b.idx") && g.find("b.idx")->i32()[2] == (1 << 30));
    CHECK(g.meta("note") && *g.meta("note") == "quote \" backslash \\");
    std::filesystem::remove(path);
}

// 2 epochs straight == 1 epoch, save, new model, load, 1 more epoch (bit-identical).
void test_resume_exact() {
    const Data        d       = make(1024, 4);
    const std::string path    = "test_resume.safetensors";
    const auto        make_ds = [&]() {
        return ml::ArrayDataset({{"x", d.x}, {"y", d.y}}, 64, /*shuffle=*/false);
    };
    const std::vector<std::shared_ptr<ml::Callback>> quiet{std::make_shared<ml::Callback>()};

    ml::ArrayDataset ds_a = make_ds();
    LogReg           a(4);
    a.compile({.optimizer = std::make_shared<ml::Adam>(0.01F)});
    a.fit(ds_a, {.epochs = 2, .callbacks = quiet});

    ml::ArrayDataset ds_b = make_ds();
    LogReg           b(4);
    b.compile({.optimizer = std::make_shared<ml::Adam>(0.01F)});
    b.fit(ds_b, {.epochs = 1, .callbacks = quiet});
    b.save(path);

    ml::ArrayDataset ds_c = make_ds();
    LogReg           c(4);
    c.compile({.optimizer = std::make_shared<ml::Adam>(0.01F), .seed = 123});  // other init
    c.load(path);
    CHECK(c.epoch() == 1 && c.step() == b.step());
    c.fit(ds_c, {.epochs = 2, .callbacks = quiet});

    CHECK(all_weights(a) == all_weights(c));
    CHECK(a.step() == c.step());
    std::filesystem::remove(path);
}

// Two halves accumulated = the whole batch (the loss is a mean: each half counts half).
void test_accumulate() {
    const Data d = make(64, 4);
    LogReg     a(4), b(4);
    for (LogReg* m : {&a, &b}) {
        m->compile({.optimizer = std::make_shared<ml::Adam>(0.01F), .seed = 5});
    }
    const auto rows = [&](int from, int to) {
        ml::Batch x;
        x.set("x", d.x.slice_rows(from, to));
        x.set("y", d.y.slice_rows(from, to));
        return x;
    };
    a.accumulate_on_batch(rows(0, 64));
    b.accumulate_on_batch(rows(0, 32));
    b.accumulate_on_batch(rows(32, 64));
    const auto pa = a.parameters(), pb = b.parameters();
    for (std::size_t i = 0; i < pa.size(); ++i) {
        for (std::int64_t k = 0; k < pa[i]->grad.numel(); ++k) {
            CHECK_NEAR(pa[i]->grad.f32()[k], pb[i]->grad.f32()[k] / 2, 1e-6);
        }
    }
    CHECK(a.step() == 0);
    CHECK(a.apply_gradients() > 0 && a.step() == 1);
    for (const ml::Parameter* p : pa) {
        CHECK(ml::ops::sum_squares(p->grad) == 0);
    }
}

// weighted_xent with equal weights is softmax_xent; with others, its gradient is that of the sum.
void test_weighted_xent() {
    constexpr int R = 4, V = 7;
    ml::Rng       rng(3);
    ml::Tensor    x = ml::Tensor::empty({R, V}), t = ml::Tensor::empty({R}, ml::DType::I32),
               w = ml::Tensor::empty({R}), nll = ml::Tensor::empty({R}),
               dx = ml::Tensor::empty({R, V}), dy = ml::Tensor::empty({R, V}), none;
    for (int i = 0; i < R * V; ++i) {
        x.f32()[i] = static_cast<float>(rng.normal());
    }
    for (int r = 0; r < R; ++r) {
        t.i32()[r] = (3 * r + 1) % V;
        w.f32()[r] = 1.0F / R;
    }
    const float loss = ml::ops::softmax_xent(x, t, {}, dx);
    ml::ops::weighted_xent(x, t, w, nll, dy);
    CHECK_NEAR(loss, (nll.f32()[0] + nll.f32()[1] + nll.f32()[2] + nll.f32()[3]) / R, 1e-6);
    for (int i = 0; i < R * V; ++i) {
        CHECK_NEAR(dx.f32()[i], dy.f32()[i], 1e-6);
    }
    const float ws[R] = {1.5F, -0.7F, 0.0F, 2.0F};
    std::copy_n(ws, R, w.f32());
    ml::ops::weighted_xent(x, t, w, nll, dy);
    const auto sum = [&] {
        ml::ops::weighted_xent(x, t, {}, nll, none);
        double s = 0;
        for (int r = 0; r < R; ++r) {
            s += static_cast<double>(ws[r]) * nll.f32()[r];
        }
        return s;
    };
    for (int i = 0; i < R * V; ++i) {
        const float old = x.f32()[i], h = 1e-2F;
        x.f32()[i]        = old + h;
        const double up   = sum();
        x.f32()[i]        = old - h;
        const double down = sum();
        x.f32()[i]        = old;
        CHECK_NEAR(dy.f32()[i], (up - down) / (2 * h), 2e-4);
    }
}

}  // namespace

int main() {
    test_learns();
    test_safetensors_roundtrip();
    test_resume_exact();
    test_accumulate();
    test_weighted_xent();
    TEST_MAIN_END();
}
