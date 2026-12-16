// The benchmark reference model: a standard Llama (RMSNorm, RoPE, causal attention, SwiGLU, no
// biases, untied head) trained on TinyStories. compare_torch.py trains the same model in PyTorch
// from the same initial weights on the same batches.
//
//   python examples/llama/prepare_data.py    # once
//   export ML_IGPU_ARENA_MB=2048             # the default 1 GB is too small while warming up
//   ./build/release/llama                    # examples/llama/llama.toml: 10 timed steps
//   ./build/release/llama train.steps=2000   # actually train it
//
// Writes to run.dir: init.safetensors (initial weights), mllib.csv (loss and gradient norm of
// every step) and weights.safetensors (trained weights).

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

#include "ml/ml.hpp"

namespace {

struct LlamaConfig {
    int   vocab, d, heads, layers, ff;
    float rope_theta, norm_eps, init_std;
};

class Llama final : public ml::Model {
public:
    explicit Llama(const LlamaConfig& c) : Model("llama") {
        embed_  = &add_module<ml::Embedding>("embed", c.vocab, c.d, ml::Manifold::Euclidean);
        blocks_ = &add_module<ml::Sequential>("blocks");
        for (int i = 0; i < c.layers; ++i) {
            blocks_->add<ml::LlamaBlock>(
                c.d,
                ml::LlamaBlockOptions{
                    .heads = c.heads, .ff = c.ff, .rope_theta = c.rope_theta, .eps = c.norm_eps
                }
            );
        }
        norm_ = &add_module<ml::RMSNorm>("norm", c.d, c.norm_eps);
        head_ = &add_module<ml::Dense>("head", c.d, c.vocab, ml::DenseOptions{.bias = false});
        for (ml::Parameter* p : parameters()) {
            if (p->shape.rank() == 2) {  // every matrix N(0, init_std), as in Hugging Face's Llama
                p->init = ml::Init::normal(c.init_std);
            }
        }
    }

    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor e      = (*embed_)(b.get("tokens"), ctx);
        const ml::Tensor h      = (*blocks_)(e, ctx);
        const ml::Tensor hn     = (*norm_)(h, ctx);
        ml::Tensor       logits = (*head_)(hn, ctx);
        ml::Tensor       dlogits =
            logits;  // the gradient overwrites the logits: nothing reads them after
        ml::Logs logs;
        logs.set("loss", ml::ops::softmax_xent(logits, b.get("target"), {}, dlogits));

        ml::Tensor dhn = ctx.ws->take(h.shape());
        ml::Tensor dh  = ctx.ws->take(h.shape());
        ml::Tensor de  = dhn;  // dhn is done with once norm_ has its gradient
        ml::Tensor none;
        head_->backward(dlogits, dhn, ctx);
        norm_->backward(dhn, dh, ctx);
        blocks_->backward(dh, de, ctx);
        embed_->backward(de, none, ctx);
        return logs;
    }

    ml::Logs test_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor h      = (*blocks_)((*embed_)(b.get("tokens"), ctx), ctx);
        const ml::Tensor logits = (*head_)((*norm_)(h, ctx), ctx);
        ml::Tensor       unused = ctx.ws->take(logits.shape());
        ml::Logs         logs;
        logs.set("loss", ml::ops::softmax_xent(logits, b.get("target"), {}, unused));
        return logs;
    }

private:
    ml::Embedding*  embed_;
    ml::Sequential* blocks_;
    ml::RMSNorm*    norm_;
    ml::Dense*      head_;
};

// Row r of the run starts at token (r * 2654435761 mod 2^32) mod (n - T): scattered over the text,
// and trivial to reproduce in another language.
class TokenWindows final : public ml::Dataset {
public:
    TokenWindows(const ml::Tensor& ids, int batch, int T, std::int64_t steps)
        : ids_(ids),
          tokens_(ml::Tensor::empty({batch, T}, ml::DType::I32)),
          target_(ml::Tensor::empty({batch, T}, ml::DType::I32)),
          batch_(batch),
          T_(T),
          steps_(steps) {
        ML_CHECK(ids_.numel() > T + 1, "the token file is shorter than data.sequence");
    }
    std::int64_t steps_per_epoch() override { return steps_; }

    ml::Batch next() override {
        const std::int32_t* ids    = ids_.i32();
        const auto          starts = static_cast<std::uint64_t>(ids_.numel() - T_);
        for (int b = 0; b < batch_; ++b, ++row_) {
            const std::uint64_t at = (row_ * 2654435761ULL % (1ULL << 32U)) % starts;
            std::copy_n(ids + at, T_, tokens_.i32() + (std::int64_t{b} * T_));
            std::copy_n(ids + at + 1, T_, target_.i32() + (std::int64_t{b} * T_));
        }
        ml::Batch out;
        out.set("tokens", tokens_).set("target", target_);
        return out;
    }

private:
    ml::Tensor    ids_, tokens_, target_;
    int           batch_, T_;
    std::int64_t  steps_;
    std::uint64_t row_ = 0;
};

}  // namespace

int main(int argc, char** argv) try {
    const ml::Config  cfg  = ml::Config::from_args(argc, argv, ML_EXAMPLES_DIR "/llama/llama.toml");
    const auto        dir  = cfg.get<std::string>("run.dir");
    const auto        seed = static_cast<std::uint64_t>(cfg.get<int>("run.seed"));
    const auto        device = ml::device_from_name(cfg.get<std::string>("run.device"));
    const auto        file   = cfg.get<std::string>("data.file");
    const auto        T      = cfg.get<int>("data.sequence");
    const LlamaConfig mc{
        .vocab      = cfg.get<int>("data.vocab"),
        .d          = cfg.get<int>("model.d"),
        .heads      = cfg.get<int>("model.heads"),
        .layers     = cfg.get<int>("model.layers"),
        .ff         = cfg.get<int>("model.ff"),
        .rope_theta = cfg.get<float>("model.rope_theta"),
        .norm_eps   = cfg.get<float>("model.norm_eps"),
        .init_std   = cfg.get<float>("model.init_std")
    };
    const auto           steps  = cfg.get<std::int64_t>("train.steps");
    const auto           warmup = cfg.get<std::int64_t>("train.warmup_steps");
    const auto           batch  = cfg.get<int>("train.batch");
    const auto           lr     = cfg.get<float>("train.lr");
    const auto           n_val  = cfg.get<std::int64_t>("train.val_batches");
    const ml::AdamConfig adam{
        .beta2        = cfg.get<float>("train.beta2"),
        .weight_decay = cfg.get<float>("train.weight_decay"),
        .clip_norm    = cfg.get<float>("train.clip_norm"),
        .muon         = cfg.get<bool>("train.muon", false)
    };
    const auto profile = cfg.get<bool>("run.profile", false);
    cfg.check_unused();
    ML_CHECK(warmup < steps, "train.warmup_steps must be below train.steps");

    const ml::TensorFile data      = ml::load_safetensors(file);
    const ml::Tensor*    train_ids = data.find("train");
    const ml::Tensor*    val_ids   = data.find("val");
    ML_CHECK(train_ids != nullptr && val_ids != nullptr, file + ": needs 'train' and 'val'");
    TokenWindows train(*train_ids, batch, T, steps);
    TokenWindows val(*val_ids, batch, T, n_val);

    Llama model(mc);
    model.compile(
        {.device = device, .optimizer = std::make_shared<ml::Adam>(lr, adam), .seed = seed}
    );
    model.summary();
    const ml::Run run(dir, cfg);
    model.save_weights(run.path("init.safetensors"));

    std::ofstream csv(run.path("mllib.csv"));
    csv.precision(9);
    csv << "step,loss,grad_norm\n";
    const auto wait_for_device = [&] {
        (void)model.parameters()[0]->value.raw();
    };
    double t0 = 0;
    for (std::int64_t s = 0; s < steps; ++s) {
        if (s == warmup) {
            wait_for_device();
            t0 = ml::monotonic_seconds();
            ml::prof::enable(profile);
            ml::reset_device_memory_peak(device);  // the window of compare_torch.py's peak
        }
        const ml::Logs logs = model.train_on_batch(train.next());
        csv << s << ',' << logs.get("loss") << ',' << logs.get("grad_norm") << '\n';
        if (s % 100 == 0 || s + 1 == steps) {
            std::printf("step %5lld  loss %.4f\n", static_cast<long long>(s), logs.get("loss"));
        }
    }
    wait_for_device();
    const double ms = 1e3 * (ml::monotonic_seconds() - t0) / static_cast<double>(steps - warmup);
    if (profile) {  // waits for every kernel: the step time is not comparable
        ml::prof::report();
        ml::prof::enable(false);
    }
    const std::size_t memory = ml::device_memory_used(device);
    const std::size_t peak   = ml::device_memory_peak(device);  // as torch's max_memory_allocated
    const double      loss   = model.evaluate(val).get("loss");
    model.save_weights(run.path("weights.safetensors"));
    std::printf(
        "mllib: %.1f ms/step  %.0f tokens/s  memory %.0f MiB (peak %.0f MiB)  validation loss "
        "%.4f\n",
        ms,
        1e3 * batch * T / ms,
        static_cast<double>(memory) / (1 << 20),
        static_cast<double>(peak) / (1 << 20),
        loss
    );
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
