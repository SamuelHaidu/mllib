#pragma once
// Top-1 mixture over two experts on a Euclidean residual stream (Switch-style routing):
//   expert 0: SwiGLU(RMSNorm(x))                 (a normal feed-forward, trainable)
//   expert 1: block(x) - x                         (any residual block, e.g. a frozen LRU block)
//   router:   p = softmax(RMSNorm(x) W + b),  e = argmax per token,  x <- x + p_e expert_e(x)
// Both experts run on every token (2 experts, short sequences; the recurrent expert also needs
// every token to keep its state consistent); only the chosen one is added. The router gets its
// gradient through p_e (as in Switch Transformer).
// Anti-collapse, training only:
//   noise    gaussian noise (std) on the logits used to choose (not on p)
//   explore  probability that a token takes a uniformly random expert, annealed linearly to 0
//            over explore_steps forward passes (keeps a starved expert receiving tokens)
//   balance  weight of the Switch load-balancing loss generalized to a target share:
//            L = balance * sum_i f_i P_i / t_i, t = (1 - target, target); smallest when the
//            token shares f follow t
//   zloss    weight of the router z-loss mean(logsumexp(logits)^2)
//   bias_rate  aux-loss-free balancing (DeepSeek-V3): a bias per expert is added to the scores
//            used to choose (never to p). After each training forward, the bias of an expert
//            that got less than its target share goes up by bias_rate, more than it: down.
//            Stored as the frozen parameter "load_bias" (checkpointed). 0 = off.

#include <memory>
#include <vector>

#include "ml/layers.hpp"

namespace ml {

struct MoEOptions {
    int           ff            = 0;  // SwiGLU hidden width, 0 = 8 d / 3 rounded up to 32
    float         eps           = 1e-6F;
    float         noise         = 1.0F;
    float         explore       = 0.1F;
    int           explore_steps = 2000;
    float         balance       = 0.01F;
    float         target        = 0.5F;  // target share of expert 1 (the block)
    float         zloss         = 1e-3F;
    float         bias_rate     = 0.0F;
    std::uint64_t seed          = 7;
};

class TopOneMoE final : public Layer {
public:
    TopOneMoE(int d, MoEOptions o = {});
    std::string type() const override { return "TopOneMoE"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

    // The second expert: a residual block (output = block(x)); call once after construction.
    template <class B, class... Args>
    B& set_block(Args&&... args) {
        auto& b = add_module<B>("block", std::forward<Args>(args)...);
        block_  = &b;
        return b;
    }
    // 1 = real token, 0 = padding; one entry per row ([B * T]). Used for the aux losses and
    // the share statistics. Empty = all tokens count.
    void                    set_mask(std::vector<float> m) { mask_ = std::move(m); }
    const std::vector<int>& choice() const { return choice_; }  // last forward, per row
    struct Stats {
        float share   = 0;  // fraction of (masked) tokens routed to the block
        float balance = 0;  // aux losses (already weighted)
        float zloss   = 0;
        float bias    = 0;  // load bias of the block minus that of the FFN
    };
    const Stats& stats() const { return stats_; }

private:
    MoEOptions         o_;
    RMSNorm *          norm_r_, *norm_f_;
    Dense*             router_;
    Parameter*         load_bias_;  // [2], frozen, updated by the balancing rule
    SwiGLU*            ffn_;
    Layer*             block_ = nullptr;
    Rng                rng_;
    std::int64_t       steps_ = 0;
    std::vector<float> mask_, p_, lse_;  // p_: [rows, 2], lse_: logsumexp of the logits
    std::vector<int>   choice_;
    Stats              stats_;
    Tensor             x_, f_, bo_, g0_, g1_;
};

}  // namespace ml
