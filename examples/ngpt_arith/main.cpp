// nGPT learns integer arithmetic (+, -, integer /, remainder %) on numbers of up to 6 digits,
// one token per digit and operator. Loss and metrics are masked to the answer: only the tokens
// after "=" count. Reports token accuracy and exact match (whole answer right, which under
// teacher forcing equals greedy decoding), with a per-operator breakdown at the end.
//
//   ./build/release/ngpt_arith                          # examples/ngpt_arith/ngpt_arith.toml
//   ./build/release/ngpt_arith data.ops=+ train.epochs=5

#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "ml/ml.hpp"

namespace {

// ---- tokens ----------------------------------------------------------------------------------

enum Tok : std::int32_t { kPlus = 10, kMinus, kDiv, kMod, kEq, kEnd, kPad, kVocab };

char tok_char(std::int32_t t) {
    static constexpr char kChars[] = "0123456789+-/%=$.";
    return t >= 0 && t < kVocab ? kChars[t] : '?';
}

std::int32_t op_token(char op) {
    switch (op) {
        case '+':
            return kPlus;
        case '-':
            return kMinus;
        case '/':
            return kDiv;
        case '%':
            return kMod;
        default:
            ml::fail(std::string("unknown op '") + op + "' (use + - / %)");
    }
}

void push_number(std::vector<std::int32_t>& s, long long v, bool reverse) {
    if (v < 0) {
        s.push_back(kMinus);
        v = -v;
    }
    const std::string digits = std::to_string(v);
    const std::size_t at     = s.size();
    for (const char c : digits) {
        s.push_back(c - '0');
    }
    if (reverse) {
        std::reverse(s.begin() + static_cast<std::ptrdiff_t>(at), s.end());
    }
}

// ---- data ------------------------------------------------------------------------------------

// Fixed length L = 2 * digits + 2 (op, =) + digits + 1 (answer incl. sign / carry) + 1 (<end>);
// input = seq[0, L-1), target = seq[1, L), mask = 1 where the target is an answer token or
// <end>. Shorter samples are padded (padding is masked out).
class ArithData final : public ml::Dataset {
public:
    ArithData(
        int batch, int digits, std::string ops, bool reverse, std::int64_t steps, std::uint64_t seed
    )
        : digits_(digits),
          ops_(std::move(ops)),
          reverse_(reverse),
          steps_(steps),
          rng_(seed) {
        ML_CHECK(!ops_.empty(), "data.ops is empty");
        for (const char c : ops_) {
            op_token(c);  // validates
        }
        const std::int64_t T = seq_len() - 1;
        tokens_              = ml::Tensor::empty({batch, T}, ml::DType::I32);
        target_              = ml::Tensor::empty({batch, T}, ml::DType::I32);
        mask_                = ml::Tensor::empty({batch, T});
    }
    int seq_len() const { return 3 * digits_ + 4; }
    struct Problem {
        char      op;
        long long x, y, r;
    };
    const std::vector<Problem>& problems() const { return meta_; }  // of the last batch
    std::int64_t                steps_per_epoch() override { return steps_; }

    ml::Batch next() override {
        const std::int64_t        B = tokens_.shape()[0];
        const std::int64_t        T = tokens_.shape()[1];
        std::vector<std::int32_t> s;
        meta_.clear();
        for (std::int64_t b = 0; b < B; ++b) {
            const char      op = ops_[rng_.below(ops_.size())];
            const long long x  = number();
            long long       y  = number();
            while ((op == '/' || op == '%') && y == 0) {
                y = number();
            }
            const long long r = op == '+' ? x + y : op == '-' ? x - y : op == '/' ? x / y : x % y;
            meta_.push_back({op, x, y, r});
            s.clear();
            push_number(s, x, false);
            s.push_back(op_token(op));
            push_number(s, y, false);
            s.push_back(kEq);
            const std::size_t eq = s.size() - 1;
            push_number(s, r, reverse_);
            s.push_back(kEnd);
            const std::size_t end = s.size() - 1;
            s.resize(static_cast<std::size_t>(T + 1), kPad);
            for (std::int64_t t = 0; t < T; ++t) {
                const auto ti            = static_cast<std::size_t>(t);
                tokens_.i32()[b * T + t] = s[ti];
                target_.i32()[b * T + t] = s[ti + 1];
                mask_.f32()[b * T + t]   = ti + 1 > eq && ti + 1 <= end ? 1.0F : 0.0F;
            }
        }
        ml::Batch batch;
        batch.set("tokens", tokens_).set("target", target_).set("mask", mask_);
        return batch;
    }

private:
    long long number() {  // digit count uniform in 1..digits, then uniform value
        const int n  = 1 + static_cast<int>(rng_.below(static_cast<std::uint64_t>(digits_)));
        long long lo = 1;
        for (int i = 1; i < n; ++i) {
            lo *= 10;
        }
        const long long first = n == 1 ? 0 : lo;
        return first
               + static_cast<long long>(rng_.below(static_cast<std::uint64_t>(lo * 10 - first)));
    }

    int                  digits_;
    std::string          ops_;
    bool                 reverse_;
    std::int64_t         steps_;
    ml::Rng              rng_;
    ml::Tensor           tokens_, target_, mask_;
    std::vector<Problem> meta_;
};

// ---- model -----------------------------------------------------------------------------------

struct ModelConfig {
    std::string type;       // ngpt | pair (complex-stream recurrent block, simple mode)
    bool        linear_io;  // pair: linear input / output projections instead of SinCos
    int         d, heads, layers, ff, context;
    float       rope_theta;
    int         window;      // attention sliding window in tokens, 0 = whole sequence
    int         lru_layers;  // LRU sidecar on the first `lru_layers` blocks
};

class ArithModel final : public ml::Model {
public:
    explicit ArithModel(const ModelConfig& c) : Model("ngpt_arith") {
        embed_  = &add_module<ml::Embedding>("embed", kVocab, c.d);
        blocks_ = &add_module<ml::Sequential>("blocks");
        ML_CHECK(c.type == "ngpt" || c.type == "pair", "model.type must be ngpt or pair");
        for (int i = 0; i < c.layers && c.type == "pair"; ++i) {
            blocks_->add<ml::PairRecurrentBlock>(
                c.d,
                ml::PairRecurrentBlockOptions{.ff = c.ff, .simple = true, .linear_io = c.linear_io}
            );
        }
        for (int i = 0; i < c.layers && c.type == "ngpt"; ++i) {
            blocks_->add<ml::NGPTBlock>(
                c.d,
                ml::BlockOptions{
                    .ff = c.ff,
                    .attention =
                        {.heads      = c.heads,
                         .rope_theta = c.rope_theta,
                         .context    = c.context,
                         .window     = c.window},
                    .lru = {.enabled = i < c.lru_layers}
                }
            );
        }
        readout_ = &add_module<ml::Readout>("readout", c.d, kVocab);
    }

    ml::Logs train_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor e       = (*embed_)(b.get("tokens"), ctx);
        const ml::Tensor h       = (*blocks_)(e, ctx);
        const ml::Tensor logits  = (*readout_)(h, ctx);
        ml::Tensor       dlogits = ctx.ws->take(logits.shape());
        const float loss = ml::ops::softmax_xent(logits, b.get("target"), b.get("mask"), dlogits);
        ml::Tensor  dh   = ctx.ws->take(h.shape());
        readout_->backward(dlogits, dh, ctx);
        ml::Tensor de = ctx.ws->take(e.shape());
        blocks_->backward(dh, de, ctx);
        ml::Tensor none;
        embed_->backward(de, none, ctx);
        return metrics(loss, logits, b);
    }

    ml::Logs test_step(const ml::Batch& b, ml::Context& ctx) override {
        const ml::Tensor logits  = forward(b, ctx);
        ml::Tensor       scratch = ctx.ws->take(logits.shape());
        return metrics(
            ml::ops::softmax_xent(logits, b.get("target"), b.get("mask"), scratch), logits, b
        );
    }

    ml::Batch predict_step(const ml::Batch& b, ml::Context& ctx) override {
        ml::Batch out;
        out.set("logits", forward(b, ctx));
        return out;
    }

private:
    static ml::Logs metrics(float loss, const ml::Tensor& logits, const ml::Batch& b) {
        ml::Logs logs;
        logs.set("loss", loss);
        logs.set("acc", ml::ops::token_accuracy(logits, b.get("target"), b.get("mask")));
        logs.set("exact", ml::ops::sequence_accuracy(logits, b.get("target"), b.get("mask")));
        return logs;
    }
    ml::Tensor forward(const ml::Batch& b, ml::Context& ctx) {
        return (*readout_)((*blocks_)((*embed_)(b.get("tokens"), ctx), ctx), ctx);
    }

    ml::Embedding*  embed_   = nullptr;
    ml::Sequential* blocks_  = nullptr;
    ml::Readout*    readout_ = nullptr;
};

// "123+45=168" next to the model's answer (argmax at the masked positions).
void show_samples(ArithModel& model, ArithData& data, int n) {
    const ml::Batch  b      = data.next();
    const ml::Tensor logits = model.predict_on_batch(b).get("logits");
    const auto       T      = logits.shape()[1];
    const auto       V      = logits.shape()[2];
    for (int i = 0; i < n; ++i) {
        std::string problem, truth, guess;
        bool        ok = true;
        for (std::int64_t t = 0; t < T; ++t) {
            const std::int64_t r = i * T + t;
            if (b.get("mask").f32()[r] == 0.0F) {
                if (truth.empty() && b.get("tokens").i32()[r] != kPad) {
                    problem += tok_char(b.get("tokens").i32()[r]);
                }
                continue;
            }
            const float* row  = logits.f32() + r * V;
            int          best = 0;
            for (int v = 1; v < V; ++v) {
                best = row[v] > row[best] ? v : best;
            }
            truth += tok_char(b.get("target").i32()[r]);
            guess += tok_char(best);
            ok = ok && best == b.get("target").i32()[r];
        }
        std::printf(
            "    %-16s %-9s model %-9s %s\n",
            problem.c_str(),
            truth.c_str(),
            guess.c_str(),
            ok ? "ok" : "WRONG"
        );
    }
}

// One CSV row per problem: op, a, b, answer, exact (all answer tokens right, teacher forcing),
// answer tokens right / total, index of the first wrong answer token (-1 when exact).
void dump_problems(
    ArithModel& model, ArithData& data, std::int64_t batches, const std::string& path
) {
    std::FILE* out = std::fopen(path.c_str(), "w");
    ML_CHECK(out != nullptr, "cannot write " + path);
    std::fprintf(out, "op,a,b,r,exact,tok_ok,tok_total,first_wrong\n");
    for (std::int64_t k = 0; k < batches; ++k) {
        const ml::Batch  b      = data.next();
        const ml::Tensor logits = model.predict_on_batch(b).get("logits");
        const auto       T      = logits.shape()[1];
        const auto       V      = logits.shape()[2];
        const auto&      probs  = data.problems();
        for (std::size_t i = 0; i < probs.size(); ++i) {
            int ok = 0, total = 0, first = -1;
            for (std::int64_t t = 0; t < T; ++t) {
                const std::int64_t r = static_cast<std::int64_t>(i) * T + t;
                if (b.get("mask").f32()[r] == 0.0F) {
                    continue;
                }
                const float* row  = logits.f32() + r * V;
                int          best = 0;
                for (int v = 1; v < V; ++v) {
                    best = row[v] > row[best] ? v : best;
                }
                if (best == b.get("target").i32()[r]) {
                    ++ok;
                } else if (first < 0) {
                    first = total;
                }
                ++total;
            }
            const auto& p = probs[i];
            std::fprintf(
                out,
                "%c,%lld,%lld,%lld,%d,%d,%d,%d\n",
                p.op,
                p.x,
                p.y,
                p.r,
                ok == total ? 1 : 0,
                ok,
                total,
                first
            );
        }
    }
    std::fclose(out);
    std::printf("wrote %lld problems to %s\n", static_cast<long long>(batches) * 64, path.c_str());
}

}  // namespace

int main(int argc, char** argv) try {
    const ml::Config cfg =
        ml::Config::from_args(argc, argv, ML_EXAMPLES_DIR "/ngpt_arith/ngpt_arith.toml");
    const auto  dir     = cfg.get<std::string>("run.dir");
    const auto  seed    = static_cast<std::uint64_t>(cfg.get<int>("run.seed", 1));
    const auto  profile = cfg.get<bool>("run.profile", false);
    const auto  digits  = cfg.get<int>("data.max_digits");
    const auto  ops     = cfg.get<std::string>("data.ops");
    const auto  reverse = cfg.get<bool>("data.reverse", false);
    ModelConfig mc{};
    mc.type           = cfg.get<std::string>("model.type", "ngpt");
    mc.linear_io      = cfg.get<bool>("model.linear_io", false);
    mc.d              = cfg.get<int>("model.d");
    mc.heads          = cfg.get<int>("model.heads");
    mc.layers         = cfg.get<int>("model.layers");
    mc.ff             = cfg.get<int>("model.ff");
    mc.rope_theta     = cfg.get<float>("model.rope_theta");
    mc.window         = cfg.get<int>("model.window", 0);
    mc.lru_layers     = cfg.get<int>("model.lru_layers", 0);
    const auto epochs = cfg.get<int>("train.epochs");
    const auto steps  = cfg.get<std::int64_t>("train.steps");
    const auto batch  = cfg.get<int>("train.batch");
    const auto lr     = cfg.get<float>("train.lr");
    const auto eval_n = cfg.get<std::int64_t>("eval.batches", 16);
    const auto ema    = cfg.get<double>("run.ema", 0.0);
    const auto dump   = cfg.get<std::string>("eval.dump", "");  // CSV of per-problem results
    const auto device = ml::device_from_name(cfg.get<std::string>("run.device", "cpu"));
    cfg.check_unused();

    ArithData train(batch, digits, ops, reverse, steps, seed);
    ArithData val(batch, digits, ops, reverse, 8, seed + 1000);

    mc.context = train.seq_len() - 1;  // keys seen by attention: sets the AdaCos init of tau
    ArithModel model(mc);
    // nGPT needs no warmup, decay or weight decay: Riemannian Adam on the sphere replaces them
    // (and the norm layers). Constant learning rate.
    model.compile({.device = device, .optimizer = std::make_shared<ml::Adam>(lr), .seed = seed});
    model.summary();
    std::printf(
        "sequence length %d, vocab %d, ops \"%s\", operands up to %d digits\n",
        train.seq_len() - 1,
        static_cast<int>(kVocab),
        ops.c_str(),
        digits
    );

    const ml::Run run(dir, cfg);
    run.resume(model);
    if (!dump.empty()) {  // analysis only: no training
        ArithData d(batch, digits, ops, reverse, 1, seed + 5000);
        dump_problems(model, d, eval_n, dump);
        return 0;
    }
    if (profile) {
        ml::prof::enable();
    }
    model.fit(train, {.epochs = epochs, .callbacks = run.callbacks(1, ema), .validation = &val});
    if (profile) {
        ml::prof::report();
        ml::prof::enable(false);
    }

    std::printf(
        "\nper operator (%lld batches of %d, answer tokens only):\n",
        static_cast<long long>(eval_n),
        batch
    );
    std::printf("  op      loss   token acc   exact\n");
    for (const char op : ops) {
        ArithData d(
            batch,
            digits,
            std::string(1, op),
            reverse,
            eval_n,
            seed + 2000 + static_cast<std::uint64_t>(op)
        );
        const ml::Logs l = model.evaluate(d);
        std::printf(
            "  %c   %8.4f   %8.4f %8.4f\n", op, l.get("loss"), l.get("acc"), l.get("exact")
        );
    }
    for (const char op : ops) {
        ArithData d(
            batch,
            digits,
            std::string(1, op),
            reverse,
            1,
            seed + 3000 + static_cast<std::uint64_t>(op)
        );
        show_samples(model, d, 3);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
