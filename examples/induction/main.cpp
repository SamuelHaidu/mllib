// Standard induction benchmark (repeated random tokens). Each sequence is a block of `block`
// random tokens from a vocab of `vocab`, repeated until the sequence is full:
//   x1 x2 ... xn x1 x2 ... xn x1 ...
// The first copy is unpredictable (loss ln vocab). On the repeats an induction head (find the
// previous occurrence of the current token, copy the token after it) predicts every token.
// Loss and accuracy are measured on the repeats only; `first_loss` on the first copy is the
// no-induction reference. Every batch draws new blocks.
//
//   ./build/release/induction                           # examples/induction/induction.toml
//   ./build/release/induction model.window=16           # repeats farther back than the window

#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "ml/ml.hpp"

namespace {

class RepeatData final : public ml::Dataset {
public:
    RepeatData(int batch, int T, int vocab, int block, std::int64_t steps, std::uint64_t seed)
        : B_(batch),
          T_(T),
          vocab_(vocab),
          block_(block),
          steps_(steps),
          rng_(seed) {
        ML_CHECK(block > 0 && block < T, "data.block must be in 1 .. sequence - 1");
        tokens_ = ml::Tensor::empty({B_, T_}, ml::DType::I32);
        target_ = ml::Tensor::empty({B_, T_}, ml::DType::I32);
        mask_   = ml::Tensor::empty({B_, T_});
        first_  = ml::Tensor::empty({B_, T_});
    }
    std::int64_t steps_per_epoch() override { return steps_; }

    ml::Batch next() override {
        std::vector<std::int32_t> blk(static_cast<std::size_t>(block_));
        for (int b = 0; b < B_; ++b) {
            for (auto& x : blk) {
                x = static_cast<std::int32_t>(rng_.below(static_cast<std::uint64_t>(vocab_)));
            }
            for (int t = 0; t < T_; ++t) {
                const std::size_t at = static_cast<std::size_t>(b * T_ + t);
                tokens_.i32()[at]    = blk[static_cast<std::size_t>(t % block_)];
                target_.i32()[at]    = blk[static_cast<std::size_t>((t + 1) % block_)];
                // target index t + 1: first copy if < block, else a repeat
                mask_.f32()[at]  = t + 1 >= block_ ? 1.0F : 0.0F;
                first_.f32()[at] = t + 1 < block_ ? 1.0F : 0.0F;
            }
        }
        ml::Batch batch;
        batch.set("tokens", tokens_).set("target", target_).set("mask", mask_).set("first", first_);
        return batch;
    }

private:
    int          B_, T_, vocab_, block_;
    std::int64_t steps_;
    ml::Rng      rng_;
    ml::Tensor   tokens_, target_, mask_, first_;
};

struct ModelConfig {
    std::string type;  // ngpt | recurrent
    int         vocab, d, heads, layers, ff, T, window, lru_layers;
    float       rope_theta;
    bool        complex;     // recurrent: complex or real state
    std::string ffn;         // sphere_recurrent: sincos | swiglu | gelu
    bool        bounded;     // sphere_recurrent: nGPT stream update (unit stream) or plain adds
    bool        sincos_out;  // sphere_recurrent: SinCos on the state read-out
    bool        simple;      // pair_recurrent: SinCos input, no write / read gates
};

class InductionModel final : public ml::Model {
public:
    explicit InductionModel(const ModelConfig& c) : Model("induction") {
        if (c.type == "pair_recurrent") {  // complex stream, per-pair gates, one residual add
            embed_  = &add_module<ml::Embedding>("embed", c.vocab, c.d);
            blocks_ = &add_module<ml::Sequential>("blocks");
            for (int i = 0; i < c.layers; ++i) {
                blocks_->add<ml::PairRecurrentBlock>(
                    c.d, ml::PairRecurrentBlockOptions{.ff = c.ff, .simple = c.simple}
                );
            }
            head_ = &add_module<ml::Readout>("readout", c.d, c.vocab);
            return;
        }
        if (c.type == "sphere_recurrent") {  // sphere weights, plain stream, complex LRU state
            embed_  = &add_module<ml::Embedding>("embed", c.vocab, c.d);
            blocks_ = &add_module<ml::Sequential>("blocks");
            for (int i = 0; i < c.layers; ++i) {
                blocks_->add<ml::RecurrentBlock>(
                    c.d,
                    ml::RecurrentBlockOptions{
                        .ff             = c.ff,
                        .complex        = c.complex,
                        .sphere         = true,
                        .sincos_ffn     = c.ffn == "sincos",
                        .gelu_ffn       = c.ffn == "gelu",
                        .bounded_stream = c.bounded,
                        .sincos_out     = c.sincos_out
                    }
                );
            }
            head_ = &add_module<ml::Readout>("readout", c.d, c.vocab);
            return;
        }
        if (c.type == "recurrent") {  // Euclidean residual stream: pre-norm blocks, plain head
            embed_  = &add_module<ml::Embedding>("embed", c.vocab, c.d, ml::Manifold::Euclidean);
            blocks_ = &add_module<ml::Sequential>("blocks");
            for (int i = 0; i < c.layers; ++i) {
                blocks_->add<ml::RecurrentBlock>(
                    c.d, ml::RecurrentBlockOptions{.ff = c.ff, .complex = c.complex}
                );
            }
            norm_ = &add_module<ml::RMSNorm>("norm", c.d);
            head_ = &add_module<ml::Dense>("head", c.d, c.vocab);
            return;
        }
        ML_CHECK(
            c.type == "ngpt",
            "model.type must be ngpt, recurrent, sphere_recurrent or pair_recurrent"
        );
        embed_  = &add_module<ml::Embedding>("embed", c.vocab, c.d);
        blocks_ = &add_module<ml::Sequential>("blocks");
        for (int i = 0; i < c.layers; ++i) {
            blocks_->add<ml::NGPTBlock>(
                c.d,
                ml::BlockOptions{
                    .ff = c.ff,
                    .attention =
                        {.heads      = c.heads,
                         .rope_theta = c.rope_theta,
                         .context    = c.T,
                         .window     = c.window},
                    .lru = {.enabled = i < c.lru_layers}
                }
            );
        }
        head_ = &add_module<ml::Readout>("readout", c.d, c.vocab);
    }

    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor e       = (*embed_)(b.get("tokens"), ctx);
        const ml::Tensor h       = (*blocks_)(e, ctx);
        const ml::Tensor hn      = norm_ != nullptr ? (*norm_)(h, ctx) : h;
        const ml::Tensor logits  = (*head_)(hn, ctx);
        ml::Tensor       dlogits = ctx.ws->take(logits.shape());
        const float loss = ml::ops::softmax_xent(logits, b.get("target"), b.get("mask"), dlogits);
        ml::Tensor  dh   = ctx.ws->take(h.shape());
        if (norm_ != nullptr) {
            ml::Tensor dhn = ctx.ws->take(h.shape());
            head_->backward(dlogits, dhn, ctx);
            norm_->backward(dhn, dh, ctx);
        } else {
            head_->backward(dlogits, dh, ctx);
        }
        ml::Tensor de = ctx.ws->take(e.shape());
        blocks_->backward(dh, de, ctx);
        ml::Tensor none;
        embed_->backward(de, none, ctx);
        return metrics(loss, logits, b, ctx);
    }

    ml::Logs test_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor logits  = forward(b, ctx);
        ml::Tensor       scratch = ctx.ws->take(logits.shape());
        return metrics(
            ml::ops::softmax_xent(logits, b.get("target"), b.get("mask"), scratch), logits, b, ctx
        );
    }

private:
    static ml::Logs metrics(
        float loss, const ml::Tensor& logits, const ml::Batch& b, ml::Context& ctx
    ) {
        ml::Tensor scratch = ctx.ws->take(logits.shape());
        ml::Logs   logs;
        logs.set("loss", loss);
        logs.set("acc", ml::ops::token_accuracy(logits, b.get("target"), b.get("mask")));
        logs.set(
            "first_loss", ml::ops::softmax_xent(logits, b.get("target"), b.get("first"), scratch)
        );
        return logs;
    }
    ml::Tensor forward(const ml::Batch& b, ml::Context& ctx) {
        const ml::Tensor h = (*blocks_)((*embed_)(b.get("tokens"), ctx), ctx);
        return (*head_)(norm_ != nullptr ? (*norm_)(h, ctx) : h, ctx);
    }

    ml::Embedding*  embed_  = nullptr;
    ml::Sequential* blocks_ = nullptr;
    ml::RMSNorm*    norm_   = nullptr;  // recurrent only
    ml::Layer*      head_   = nullptr;  // Readout (ngpt) or Dense (recurrent)
};

}  // namespace

int main(int argc, char** argv) try {
    const ml::Config cfg =
        ml::Config::from_args(argc, argv, ML_EXAMPLES_DIR "/induction/induction.toml");
    const auto  dir    = cfg.get<std::string>("run.dir");
    const auto  seed   = static_cast<std::uint64_t>(cfg.get<int>("run.seed", 1));
    const auto  ema    = cfg.get<double>("run.ema", 0.0);
    const auto  device = ml::device_from_name(cfg.get<std::string>("run.device", "igpu"));
    const auto  block  = cfg.get<int>("data.block");
    ModelConfig mc{};
    mc.type       = cfg.get<std::string>("model.type", "ngpt");
    mc.complex    = cfg.get<bool>("model.complex", true);
    mc.ffn        = cfg.get<std::string>("model.ffn", "sincos");
    mc.bounded    = cfg.get<bool>("model.bounded_stream", false);
    mc.sincos_out = cfg.get<bool>("model.sincos_out", false);
    mc.simple     = cfg.get<bool>("model.simple", false);
    ML_CHECK(
        mc.ffn == "sincos" || mc.ffn == "swiglu" || mc.ffn == "gelu",
        "model.ffn must be sincos, swiglu or gelu"
    );
    mc.vocab          = cfg.get<int>("data.vocab");
    mc.T              = cfg.get<int>("data.sequence");
    mc.d              = cfg.get<int>("model.d");
    mc.heads          = cfg.get<int>("model.heads");
    mc.layers         = cfg.get<int>("model.layers");
    mc.ff             = cfg.get<int>("model.ff");
    mc.rope_theta     = cfg.get<float>("model.rope_theta");
    mc.window         = cfg.get<int>("model.window");
    mc.lru_layers     = cfg.get<int>("model.lru_layers");
    const auto epochs = cfg.get<int>("train.epochs");
    const auto steps  = cfg.get<std::int64_t>("train.steps");
    const auto batch  = cfg.get<int>("train.batch");
    const auto lr     = cfg.get<float>("train.lr");
    cfg.check_unused();

    InductionModel model(mc);
    model.compile({.device = device, .optimizer = std::make_shared<ml::Adam>(lr), .seed = seed});
    model.summary();
    std::printf(
        "vocab %d, blocks of %d random tokens repeated to %d tokens, window %d; first-copy "
        "loss without induction = ln %d = %.3f\n",
        mc.vocab,
        block,
        mc.T,
        mc.window,
        mc.vocab,
        std::log(static_cast<double>(mc.vocab))
    );

    const ml::Run run(dir, cfg);
    run.resume(model);
    RepeatData train(
        batch,
        mc.T,
        mc.vocab,
        block,
        steps,
        seed + (7919 * static_cast<std::uint64_t>(model.epoch()))
    );
    RepeatData val(batch, mc.T, mc.vocab, block, 8, seed + 1000);
    model.fit(train, {.epochs = epochs, .callbacks = run.callbacks(1, ema), .validation = &val});
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
