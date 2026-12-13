#pragma once
// nGPT building blocks: a normalized transformer whose residual stream lives on the unit
// sphere. Every projection is a SinCosDense (unit-norm output), so every activation is in
// [-1, 1]; the learned temperatures (attention tau per head, readout scale, SinCos
// temperatures) are the only unbounded values.
//
//   h <- normalize(h + sigmoid(alpha_a) (Attention(h) - h))
//   h <- normalize(h + sigmoid(alpha_m) (FFN(h) - h))
//
// Sequence tensors are [B, T, d].

#include <string>

#include "ml/layers.hpp"

namespace ml {

// out = normalize(h + sigmoid(alpha) (y - h)), the nGPT residual update. Two inputs, so it is
// a Module with its own signatures rather than a Layer.
class StreamUpdate final : public Module {
public:
    explicit StreamUpdate(int d, float init_rate = 0.1F);  // sigmoid(alpha) starts at init_rate
    std::string type() const override { return "StreamUpdate"; }
    void        forward(const Tensor& h, const Tensor& y, Tensor& out, Context& ctx);
    void        backward(const Tensor& dout, Tensor& dh, Tensor& dy, Context& ctx);

private:
    Parameter* alpha_ = nullptr;  // [d]
    Tensor     h_, y_, out_, inv_;
};

struct AttentionOptions {
    int   heads      = 4;
    float rope_theta = 10000.0F;
    int   context    = 0;       // longest sequence (keys); sets the AdaCos init of tau
    float tau        = 0;       // initial per-head temperature, 0 = adacos_scale(context)
                                // (sqrt(head dim) when context is 0)
    int  window       = 0;      // sliding window in tokens (attend to the last `window`), 0 = all
    bool second_query = false;  // q2 heads over the same k, v -> o2 (input of the LRU sidecar)
};

// Causal self-attention. q, k, v: SinCosDense with one unit-norm group per head (q, k carry
// the RoPE phase), so <q, k> is a cosine; scores = tau_h cos, tau learned per head. Each head's
// output is a convex combination of unit vectors (norm <= 1), the concatenation up to sqrt(H):
// it is L2-normalized before o (SinCosDense back to one unit vector), so o also sees cosines.
// With second_query, a second set of query heads q2 (own tau2) attends over the same k, v and
// goes through its own o2: a second output y2 (forward2 / backward2).
class CausalSelfAttention final : public Layer {
public:
    CausalSelfAttention(int d, AttentionOptions o = {});
    std::string type() const override { return "CausalSelfAttention"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;
    // y2 / dy2 are used only with second_query.
    void forward2(const Tensor& x, Tensor& y, Tensor& y2, Context& ctx);
    void backward2(const Tensor& dy, const Tensor& dy2, Tensor& dx, Context& ctx);

private:
    int          d_, heads_, window_;
    SinCosDense *q_, *k_, *v_, *o_;
    SinCosDense *q2_ = nullptr, *o2_ = nullptr;
    Parameter*   tau_  = nullptr;  // [heads]
    Parameter*   tau2_ = nullptr;  // [heads]
    Shape        x_shape_;
    Tensor       q_out_, k_out_, v_out_, probs_, a_unit_, a_inv_;
    Tensor       q2_out_, probs2_, a2_unit_, a2_inv_;
};

// Optional LRU sidecar of a block: keeps state beyond the attention window.
//   s_t = lambda s_{t-1} + sqrt(1 - lambda^2) o2_t     (fp32 state, lambda per channel, learned)
//   h  <- normalize(h + sigmoid(alpha_l) (FFN_l(SinCosDense(s)) - h))   after the attention update
struct LruOptions {
    bool  enabled = false;
    int   ff      = 0;     // sidecar feed-forward width, 0 = 4 d
    float r_min   = 0.9F;  // initial decays spread log-uniformly in timescale over [r_min, r_max]
    float r_max   = 0.999F;
    bool  carry   = false;  // keep the final state as the next forward's initial state
};

struct BlockOptions {
    int              ff = 0;  // feed-forward width, 0 = 4 d
    AttentionOptions attention;
    float            update_rate = 0.1F;  // initial sigmoid(alpha) of the stream updates
    LruOptions       lru{};
};

// One nGPT block: attention + stream update, SinCos feed-forward + stream update. Backward is
// written by hand through the whole block.
class NGPTBlock final : public Layer {
public:
    NGPTBlock(int d, BlockOptions o = {});
    std::string type() const override { return "NGPTBlock"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;
    // Forget the carried LRU state (start of a new sequence / session).
    void reset_state() { state_ = Tensor(); }

private:
    int                  ff_;
    int                  lff_ = 0;  // sidecar feed-forward width
    LruOptions           lru_;
    CausalSelfAttention* attn_;
    StreamUpdate*        update_attn_;
    SinCosDense *        ffn_in_, *ffn_out_;
    StreamUpdate*        update_ffn_;
    // LRU sidecar (lru_.enabled)
    Parameter*    nu_       = nullptr;  // [d], lambda = exp(-exp(nu))
    SinCosDense*  lru_read_ = nullptr;  // d -> d, reads the fp32 state onto the sphere
    SinCosDense * lru_in_ = nullptr, *lru_out_ = nullptr;
    StreamUpdate* update_lru_ = nullptr;
    Tensor        state_;         // carried state [B, d]
    Tensor        a2_, h0_, hs_;  // saved for backward
    Shape         x_shape_;
};

struct LRUBlockOptions {
    int   ff          = 0;     // feed-forward width, 0 = 4 d
    float r_min       = 0.9F;  // initial decays, log-uniform timescales in [r_min, r_max]
    float r_max       = 0.999F;
    bool  carry       = false;  // final state = next forward's initial state
    float update_rate = 0.1F;   // initial sigmoid(alpha) of the stream update
};

// Recurrent block, no attention:
//   u   = SinCosDense(h)                                 input projection onto the sphere
//   s_t = lambda s_{t-1} + sqrt(1 - lambda^2) u_t        fp32 state, lambda = exp(-exp(nu))
//   h  <- normalize(h + sigmoid(alpha) (FFN(SinCosDense(s)) - h))
class LRUBlock final : public Layer {
public:
    LRUBlock(int d, LRUBlockOptions o = {});
    std::string type() const override { return "LRUBlock"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;
    void        reset_state() { state_ = Tensor(); }

private:
    int             ff_;
    LRUBlockOptions o_;
    SinCosDense *   in_, *read_, *ffn_in_, *ffn_out_;
    Parameter*      nu_ = nullptr;  // [d]
    StreamUpdate*   update_;
    Tensor          state_;
    Tensor          u_, h0_, hs_;
    Shape           x_shape_;
};

struct RGLRUBlockOptions {
    int   ff          = 0;       // feed-forward width, 0 = 4 d
    float c           = 8.0F;    // gate sharpness: a_t = lambda^(c r_t)
    float r_min       = 0.9F;    // initial lambda^c spread log-uniformly in timescale over
    float r_max       = 0.999F;  // [r_min, r_max] (the decay with the recurrence gate fully open)
    bool  carry       = false;
    float update_rate = 0.1F;
};

// Gated recurrent block (RG-LRU, Griffin): input-dependent write, recurrence and read gates.
//   u = SinCosDense(x);  i, r, o = sigmoid(Dense(x))          (three gates, d each)
//   a_t = lambda^(c r_t);  s_t = a_t s_{t-1} + sqrt(1 - a_t^2) (i_t u_t)     fp32 state
//   x <- normalize(x + sigmoid(alpha) (FFN(SinCosDense(s o)) - x))
class RGLRUBlock final : public Layer {
public:
    RGLRUBlock(int d, RGLRUBlockOptions o = {});
    std::string type() const override { return "RGLRUBlock"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;
    void        reset_state() { state_ = Tensor(); }

private:
    int               ff_;
    RGLRUBlockOptions o_;
    SinCosDense *     in_, *read_, *ffn_in_, *ffn_out_;
    Dense *           gate_i_, *gate_r_, *gate_o_;
    Parameter*        nu_ = nullptr;  // [d]
    StreamUpdate*     update_;
    Tensor            state_;
    Tensor            u_, i_, r_, o_gate_, v_, h0_, hs_;
    Shape             x_shape_;
};

// Cosine logits: y = scale * h E^T, E [vocab, d] with unit rows, scale learned.
class Readout final : public Layer {
public:
    Readout(int d, int vocab, float init_scale = 0);  // 0 = adacos_scale(vocab)
    std::string type() const override { return "Readout"; }
    Shape       output_shape(const Shape& in) const override { return in.with_last(vocab_); }
    void        forward(const Tensor& h, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    int        d_, vocab_;
    Parameter* w_     = nullptr;  // [vocab, d]
    Parameter* scale_ = nullptr;  // [1]
    Tensor     h_, cos_;
};

}  // namespace ml
