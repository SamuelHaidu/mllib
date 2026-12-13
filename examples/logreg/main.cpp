// Logistic regression, end to end: config, synthetic data, a Model with a hand-written
// train step, fit with Keras-style logs, checkpoints, resume.
//
//   ./build/release/logreg                       # examples/logreg/logreg.toml
//   ./build/release/logreg my.toml train.lr=3e-3 # file + overrides
// Running it again with the same run.dir resumes from runs/<dir>/last.safetensors.

#include <cstdio>
#include <exception>

#include "ml/ml.hpp"

namespace {

class LogisticRegression final : public ml::Model {
public:
    explicit LogisticRegression(int features) : Model("logreg") {
        dense_   = &add_module<ml::Dense>("dense", features, 1);
        sigmoid_ = &add_module<ml::Sigmoid>("sigmoid");
    }

    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor& y = b.get("y");
        // forward
        const ml::Tensor z = (*dense_)(b.get("x"), ctx);
        const ml::Tensor p = (*sigmoid_)(z, ctx);
        // loss: value and gradient in one call
        ml::Tensor  dp   = ctx.ws->take(p.shape());
        const float loss = ml::ops::bce(p, y, {}, dp);
        // backward, reverse order (grads accumulate into the parameters)
        ml::Tensor dz = ctx.ws->take(z.shape());
        sigmoid_->backward(dp, dz, ctx);
        ml::Tensor no_dx;  // input gradient not needed
        dense_->backward(dz, no_dx, ctx);

        ml::Logs logs;
        logs.set("loss", loss);
        logs.set("acc", ml::ops::binary_accuracy(p, y));
        return logs;
    }

    ml::Logs test_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor& y  = b.get("y");
        const ml::Tensor  p  = (*sigmoid_)((*dense_)(b.get("x"), ctx), ctx);
        ml::Tensor        dp = ctx.ws->take(p.shape());
        ml::Logs          logs;
        logs.set("loss", ml::ops::bce(p, y, {}, dp));
        logs.set("acc", ml::ops::binary_accuracy(p, y));
        return logs;
    }

    ml::Batch predict_step(const ml::Batch& b, ml::Context& ctx) override {
        ml::Batch out;
        out.set("p", (*sigmoid_)((*dense_)(b.get("x"), ctx), ctx));
        return out;
    }

private:
    ml::Dense*   dense_   = nullptr;
    ml::Sigmoid* sigmoid_ = nullptr;
};

// y = [x . w + noise * n > 0], x ~ N(0, I), w a random unit vector.
void make_data(
    std::int64_t n, int d, double noise, std::uint64_t seed, ml::Tensor& x, ml::Tensor& y
) {
    ml::Rng            rng(seed);
    std::vector<float> w(static_cast<std::size_t>(d));
    double             norm = 0;
    for (float& v : w) {
        v = static_cast<float>(rng.normal());
        norm += static_cast<double>(v) * v;
    }
    for (float& v : w) {
        v = static_cast<float>(v / std::sqrt(norm));
    }
    x = ml::Tensor::empty({n, d});
    y = ml::Tensor::empty({n, 1});
    for (std::int64_t i = 0; i < n; ++i) {
        double s = noise * rng.normal();
        for (int j = 0; j < d; ++j) {
            const auto v       = static_cast<float>(rng.normal());
            x.f32()[i * d + j] = v;
            s += static_cast<double>(v) * w[static_cast<std::size_t>(j)];
        }
        y.f32()[i] = s > 0 ? 1.0F : 0.0F;
    }
}

}  // namespace

int main(int argc, char** argv) try {
    const ml::Config cfg = ml::Config::from_args(argc, argv, ML_EXAMPLES_DIR "/logreg/logreg.toml");
    const auto       dir = cfg.get<std::string>("run.dir");
    const auto       seed     = cfg.get<int>("run.seed", 1);
    const auto       samples  = cfg.get<std::int64_t>("data.samples");
    const auto       features = cfg.get<int>("data.features");
    const auto       noise    = cfg.get<double>("data.noise");
    const auto       val_frac = cfg.get<double>("data.validation", 0.2);
    const auto       epochs   = cfg.get<int>("train.epochs");
    const auto       batch    = cfg.get<int>("train.batch");
    const auto       lr       = cfg.get<float>("train.lr");
    const auto       ema      = cfg.get<double>("run.ema", 0.0);
    const auto       device   = ml::device_from_name(cfg.get<std::string>("run.device", "cpu"));
    cfg.check_unused();

    ml::Tensor x, y;
    make_data(samples, features, noise, static_cast<std::uint64_t>(seed), x, y);
    const auto       n_val = static_cast<std::int64_t>(static_cast<double>(samples) * val_frac);
    ml::ArrayDataset train(
        {{"x", x.slice_rows(n_val, samples)}, {"y", y.slice_rows(n_val, samples)}},
        batch,
        /*shuffle=*/true,
        static_cast<std::uint64_t>(seed)
    );
    ml::ArrayDataset val(
        {{"x", x.slice_rows(0, n_val)}, {"y", y.slice_rows(0, n_val)}},
        batch,
        /*shuffle=*/false
    );

    LogisticRegression model(features);
    model.compile(
        {.device    = device,
         .optimizer = std::make_shared<ml::Adam>(lr),
         .seed      = static_cast<std::uint64_t>(seed)}
    );
    model.summary();

    const ml::Run run(dir, cfg);
    run.resume(model);
    model.fit(train, {.epochs = epochs, .callbacks = run.callbacks(1, ema), .validation = &val});

    const ml::Logs final_logs = model.evaluate(val);
    std::printf("validation: loss %.4f  acc %.4f\n", final_logs.get("loss"), final_logs.get("acc"));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
