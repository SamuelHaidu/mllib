#pragma once
// Standard Llama block in the same Euclidean conventions as the vanilla RecurrentBlock, so the
// two can share a residual stream (and be mixed / routed): pre-norm RMSNorm, plain residual
// adds, SwiGLU feed-forward, Dense projections without bias, Adam / AdamW / Muon as usual.

#include "ml/layers.hpp"

namespace ml {

struct LlamaBlockOptions {
    int           heads = 4;
    int           ff = 0;  // SwiGLU hidden width, 0 = 8 d / 3 rounded up to 32 (as RecurrentBlock)
    float         rope_theta = 10000.0F;
    float         eps        = 1e-6F;  // RMSNorm epsilon
    int           window     = 0;      // sliding window in tokens, 0 = full causal attention
    bool          ffn = true;  // false: attention sublayer only (e.g. followed by a TopOneMoE)
    float         ffn_dropout = 0.0F;  // share of the feed-forward's outputs set to 0 in training
    std::uint64_t seed        = 1;     // of the dropout masks
};

// x <- x + o(attn(rope(q(n)), rope(k(n)), v(n))),  n = RMSNorm(x),  scores q.k / sqrt(dh)
// x <- x + SwiGLU(RMSNorm(x))
class LlamaBlock final : public Layer {
public:
    LlamaBlock(int d, LlamaBlockOptions o = {});
    std::string type() const override { return "LlamaBlock"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

    // Decoding with a KV cache: begin_decode allocates the cache for B rows and Tmax positions;
    // step runs one position t for every row (x, y [B, 1, d]), same result as forward on the
    // whole prefix.
    void begin_decode(int B, int Tmax, Device dev);
    void step(const Tensor& x, Tensor& y, int t, Context& ctx);
    void end_decode() { kc_ = vc_ = {}; }  // frees the cache
    // Tests: every training forward reuses the dropout mask of the last one (same shape).
    void keep_dropout_mask(bool keep) { keep_mask_ = keep; }

private:
    int               d_, dh_;
    LlamaBlockOptions o_;
    RMSNorm *         norm1_, *norm2_ = nullptr;
    Dense *           q_, *k_, *v_, *o_proj_;
    SwiGLU*           ffn_ = nullptr;
    Parameter*        scale_;  // [heads], fixed 1 / sqrt(dh), not trained
    Shape             x_shape_;
    Tensor            qr_, kr_, vv_, probs_, att_;
    Tensor            kc_, vc_;  // decoding cache [B, Tmax, d]
    Rng               rng_;
    Tensor            mask_;  // dropout of the last training forward: 0 or 1 / (1 - p)
    bool              keep_mask_ = false;
};

}  // namespace ml
