// nGPT on a copy task, end to end: token embedding on the sphere, nGPT blocks (SinCos
// projections, causal attention with RoPE phases, stream updates), cosine readout, masked
// softmax cross-entropy, all with hand-written backward. Optional profiler report.
//
//   ./build/release/ngpt_copy                                  # examples/ngpt_copy/ngpt_copy.toml
//   ./build/release/ngpt_copy run.profile=true train.epochs=1  # where the time goes

#include <cstdio>
#include <exception>

#include "ml/ml.hpp"

namespace {

// Sequences [x_1 .. x_L, SEP, x_1 .. x_L]; input = all but the last token, target = all but
// the first, mask = 1 on the copy (positions L .. 2L - 1). Fresh random data every batch.
class CopyData final : public ml::Dataset {
public:
    CopyData(int batch, int length, int vocab, std::int64_t steps, std::uint64_t seed)
        : length_(length),
          vocab_(vocab),
          steps_(steps),
          rng_(seed) {
        const std::int64_t T = 2 * length;
        tokens_              = ml::Tensor::empty({batch, T}, ml::DType::I32);
        target_              = ml::Tensor::empty({batch, T}, ml::DType::I32);
        mask_                = ml::Tensor::empty({batch, T});
    }
    std::int64_t steps_per_epoch() override { return steps_; }
    ml::Batch    next() override {
        const std::int64_t B = tokens_.shape()[0];
        const std::int64_t T = tokens_.shape()[1];
        std::vector<int>   seq(static_cast<std::size_t>(T + 1));
        for (std::int64_t b = 0; b < B; ++b) {
            for (int i = 0; i < length_; ++i) {
                seq[static_cast<std::size_t>(i)] =
                    1 + static_cast<int>(rng_.below(static_cast<std::uint64_t>(vocab_ - 1)));
                seq[static_cast<std::size_t>(length_ + 1 + i)] = seq[static_cast<std::size_t>(i)];
            }
            seq[static_cast<std::size_t>(length_)] = 0;  // separator
            for (std::int64_t t = 0; t < T; ++t) {
                tokens_.i32()[b * T + t] = seq[static_cast<std::size_t>(t)];
                target_.i32()[b * T + t] = seq[static_cast<std::size_t>(t + 1)];
                mask_.f32()[b * T + t]   = t >= length_ ? 1.0F : 0.0F;
            }
        }
        ml::Batch batch;
        batch.set("tokens", tokens_).set("target", target_).set("mask", mask_);
        return batch;
    }

private:
    int          length_, vocab_;
    std::int64_t steps_;
    ml::Rng      rng_;
    ml::Tensor   tokens_, target_, mask_;
};

struct Config {
    int   vocab, d, heads, layers, ff, context;
    float rope_theta;
};

class CopyModel final : public ml::Model {
public:
    explicit CopyModel(const Config& c) : Model("ngpt_copy") {
        embed_  = &add_module<ml::Embedding>("embed", c.vocab, c.d);
        blocks_ = &add_module<ml::Sequential>("blocks");
        for (int i = 0; i < c.layers; ++i) {
            blocks_->add<ml::NGPTBlock>(
                c.d,
                ml::BlockOptions{
                    .ff = c.ff,
                    .attention =
                        {.heads = c.heads, .rope_theta = c.rope_theta, .context = c.context}
                }
            );
        }
        readout_ = &add_module<ml::Readout>("readout", c.d, c.vocab);
    }

    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        // forward
        const ml::Tensor e      = (*embed_)(b.get("tokens"), ctx);
        const ml::Tensor h      = (*blocks_)(e, ctx);
        const ml::Tensor logits = (*readout_)(h, ctx);
        // loss: value and gradient
        ml::Tensor  dlogits = ctx.ws->take(logits.shape());
        const float loss = ml::ops::softmax_xent(logits, b.get("target"), b.get("mask"), dlogits);
        // backward, reverse order
        ml::Tensor dh = ctx.ws->take(h.shape());
        readout_->backward(dlogits, dh, ctx);
        ml::Tensor de = ctx.ws->take(e.shape());
        blocks_->backward(dh, de, ctx);
        ml::Tensor none;
        embed_->backward(de, none, ctx);

        ml::Logs logs;
        logs.set("loss", loss);
        logs.set("acc", ml::ops::token_accuracy(logits, b.get("target"), b.get("mask")));
        return logs;
    }

    ml::Logs test_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor logits  = forward(b, ctx);
        ml::Tensor       scratch = ctx.ws->take(logits.shape());
        ml::Logs         logs;
        logs.set("loss", ml::ops::softmax_xent(logits, b.get("target"), b.get("mask"), scratch));
        logs.set("acc", ml::ops::token_accuracy(logits, b.get("target"), b.get("mask")));
        return logs;
    }

    ml::Batch predict_step(const ml::Batch& b, ml::Context& ctx) override {
        ml::Batch out;
        out.set("logits", forward(b, ctx));
        return out;
    }

private:
    ml::Tensor forward(const ml::Batch& b, ml::Context& ctx) {
        return (*readout_)((*blocks_)((*embed_)(b.get("tokens"), ctx), ctx), ctx);
    }

    ml::Embedding*  embed_   = nullptr;
    ml::Sequential* blocks_  = nullptr;
    ml::Readout*    readout_ = nullptr;
};

// Prints one sequence: the copy the model should produce, and what it predicts.
void show_sample(CopyModel& model, CopyData& data, int length) {
    const ml::Batch  b      = data.next();
    const ml::Batch  out    = model.predict_on_batch(b);
    const ml::Tensor logits = out.get("logits");
    const auto       V      = logits.shape()[2];
    const auto       T      = logits.shape()[1];
    std::printf("sample: input ");
    for (int t = 0; t < length; ++t) {
        std::printf("%d ", b.get("tokens").i32()[t]);
    }
    std::printf("\n        copy  ");
    for (std::int64_t t = length; t < T; ++t) {
        const float* row  = logits.f32() + t * V;
        int          best = 0;
        for (int v = 1; v < V; ++v) {
            best = row[v] > row[best] ? v : best;
        }
        const bool ok = best == b.get("target").i32()[t];
        std::printf(ok ? "%d " : "[%d] ", best);
    }
    std::printf("  ([x] = wrong)\n");
}

}  // namespace

int main(int argc, char** argv) try {
    const ml::Config cfg =
        ml::Config::from_args(argc, argv, ML_EXAMPLES_DIR "/ngpt_copy/ngpt_copy.toml");
    const auto dir     = cfg.get<std::string>("run.dir");
    const auto seed    = static_cast<std::uint64_t>(cfg.get<int>("run.seed", 1));
    const auto profile = cfg.get<bool>("run.profile", false);
    Config     mc{};
    mc.vocab          = cfg.get<int>("data.vocab");
    const auto length = cfg.get<int>("data.length");
    mc.context        = 2 * length;  // keys seen by attention: sets the AdaCos init of tau
    mc.d              = cfg.get<int>("model.d");
    mc.heads          = cfg.get<int>("model.heads");
    mc.layers         = cfg.get<int>("model.layers");
    mc.ff             = cfg.get<int>("model.ff");
    mc.rope_theta     = cfg.get<float>("model.rope_theta");
    const auto epochs = cfg.get<int>("train.epochs");
    const auto steps  = cfg.get<std::int64_t>("train.steps");
    const auto batch  = cfg.get<int>("train.batch");
    const auto lr     = cfg.get<float>("train.lr");
    const auto ema    = cfg.get<double>("run.ema", 0.0);
    const auto device = ml::device_from_name(cfg.get<std::string>("run.device", "cpu"));
    cfg.check_unused();

    CopyData train(batch, length, mc.vocab, steps, seed);
    CopyData val(batch, length, mc.vocab, 8, seed + 1000);

    CopyModel model(mc);
    // nGPT needs no warmup, decay or weight decay: Riemannian Adam on the sphere replaces them
    // (and the norm layers). Constant learning rate.
    model.compile({.device = device, .optimizer = std::make_shared<ml::Adam>(lr), .seed = seed});
    model.summary();

    const ml::Run run(dir, cfg);
    run.resume(model);
    if (profile) {
        ml::prof::enable();
    }
    model.fit(train, {.epochs = epochs, .callbacks = run.callbacks(1, ema), .validation = &val});
    if (profile) {
        ml::prof::report();
        ml::prof::enable(false);
    }
    const ml::Logs v = model.evaluate(val);
    std::printf(
        "validation: loss %.4f  copy accuracy %.4f (chance %.4f)\n",
        v.get("loss"),
        v.get("acc"),
        1.0 / (mc.vocab - 1)
    );
    show_sample(model, val, length);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
