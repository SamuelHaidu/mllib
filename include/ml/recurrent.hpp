#pragma once
// Euclidean residual-stream recurrent block (Griffin-style, Llama conventions): pre-norm
// RMSNorm, a gated linear recurrence as the token mixer, a SwiGLU feed-forward, plain residual
// adds. No sphere constraints, so Adam / AdamW applies as usual.

#include "ml/layers.hpp"
#include "ml/ngpt.hpp"
#include "ml/ops.hpp"

namespace ml {

struct RecurrentBlockOptions {
    int   width     = 0;            // recurrence channels (complex channels if complex), 0 = d
    int   ff        = 0;            // SwiGLU hidden width, 0 = 8 d / 3 rounded up to 32
    bool  complex   = true;         // complex state (decay + rotation) or real (decay only)
    bool  gated     = true;         // false: plain LRU, the same lambda at every token
    bool  ffn       = true;         // false: the recurrence only, without the feed-forward branch
    float c         = 8.0F;         // gate sharpness: a_t = lambda^(c r_t)
    float r_min     = 0.9F;         // initial |lambda|^c spread log-uniformly in timescale over
    float r_max     = 0.999F;       // [r_min, r_max] (the decay with the recurrence gate open)
    float max_phase = 3.14159265F;  // initial c theta spread over [0, max_phase] rad per step
    bool  carry     = false;        // final state = next forward's initial state (truncated BPTT)
    float eps       = 1e-6F;        // RMSNorm epsilon
    // Sphere variant: no RMSNorm, every projection (in, gates, out) on the unit sphere
    // (SphereCols, Riemannian Adam). The residual stream is plain adds with no normalization;
    // only the LRU state, nu, theta and the gate biases are Euclidean.
    bool sphere = false;
    // Feed-forward branch:
    //   Euclidean: SwiGLU, or with gelu_ffn Dense(d, ff) -> GELU -> Dense(ff, d).
    //   Sphere: SphereGELU if gelu_ffn, else SinCosDense(d, ff) -> SinCosDense(ff, d) if
    //   sincos_ffn (one learned temperature each, input_temp = false), else SphereSwiGLU.
    bool sincos_ffn = true;
    bool gelu_ffn   = false;
    // Sphere variant: bounded (nGPT) stream instead of plain adds. Both branches go
    //   x <- normalize(x + sigmoid(alpha) (normalize(branch) - x)),  alpha [d] learned per branch,
    // so the stream stays on the unit sphere (inputs must be unit: sphere Embedding).
    bool bounded_stream = false;
    // Sphere variant: state read-out through SinCosDense(2 w -> d) with one learned temperature,
    // so the mixer output m has length 1 and every number in [-1, 1] (like the SinCos FFN).
    bool  sincos_out  = false;
    float update_rate = 0.1F;  // initial sigmoid(alpha)
};

// x  <- x + out(h * o),   h = LRU(i * in(n), r),   n = RMSNorm(x)
// x  <- x + SwiGLU(RMSNorm(x))
// i, o, r = sigmoid(Dense(n)): input, output (read) and recurrence gates, per channel.
// Complex: in, i, o, h have 2 w entries per token (w real parts, then w imaginary parts),
//   a_t = exp(c r_t (-exp(nu) + i theta)),  h_t = a_t h_{t-1} + sqrt(1 - |a_t|^2) (i_t u_t).
// Real: the RG-LRU of Griffin with w channels (a_t = exp(-c r_t exp(nu))).
// gated = false: the LRU of Orvieto et al., i = o = 1 and a_t = lambda = exp(-exp(nu) + i theta).
// The state is fp32 and unbounded only through the input: |h| stays O(|i u|) by the
// sqrt(1 - |a|^2) normalization.
class RecurrentBlock final : public Layer {
public:
    RecurrentBlock(int d, RecurrentBlockOptions o = {});
    std::string type() const override { return "RecurrentBlock"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;
    void        reset_state() { state_ = Tensor(); }
    // Decoding one position at a time: carry the state from each forward to the next.
    void set_carry(bool carry) { o_.carry = carry; }

private:
    int                   w_, ws_;  // channels, state entries per token (2 w complex, w real)
    RecurrentBlockOptions o_;
    RMSNorm *             norm1_ = nullptr, *norm2_ = nullptr;  // null in the sphere variant
    Dense*                in_;
    Dense *               gate_i_ = nullptr, *gate_r_ = nullptr, *gate_o_ = nullptr;
    Layer*                out_;              // Dense, or SinCosDense when sincos_out
    Layer*                ffn_   = nullptr;  // SwiGLU, SphereSwiGLU, or Sequential(SinCosDense x 2)
    Parameter*            nu_    = nullptr;  // [w]
    Parameter*            theta_ = nullptr;  // [w], complex only
    StreamUpdate *        update1_ = nullptr, *update2_ = nullptr;  // bounded stream only
    Tensor                state_;
    ops::GatedLru         lru_;  // what the recurrence read
    Tensor                hs_, mn_, minv_;
    Shape                 x_shape_;
};

// Complex gated LRU with input-dependent rotation, one weight matrix:
//   p = x W + b  (W [in, 4w]),  split into a, theta, ur, ui (w each)
//   per channel k: g = sigmoid(a_k),  h_k = g e^(i theta_k) h_k(previous) + (1 - g)(ur_k + i ui_k)
// Output [Re h | Im h | x] (2w + in numbers) with append_input, else [Re h | Im h]. No norm, no
// residual: stack layers by feeding each output to the next (widths grow by 2w per layer).
class ComplexGateLRU final : public Layer {
public:
    ComplexGateLRU(int in, int w, bool append_input = true);
    std::string type() const override { return "ComplexGateLRU"; }
    Shape       output_shape(const Shape& s) const override;
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;
    int         out_width() const { return (2 * w_) + (append_ ? in_ : 0); }

private:
    int    in_, w_;
    bool   append_;
    Dense* proj_;
    Tensor p_, h0_, h_;
    Shape  x_shape_;
};

struct PairRecurrentBlockOptions {
    int   ff        = 0;            // SinCos FFN hidden width, 0 = 2 d
    float c         = 8.0F;         // gate sharpness: a_t = lambda^(c r_t)
    float r_min     = 0.9F;         // initial |lambda|^c spread log-uniformly in timescale over
    float r_max     = 0.999F;       // [r_min, r_max]
    float max_phase = 3.14159265F;  // initial c theta spread over [0, max_phase] rad per step
    bool  carry     = false;        // final state = next forward's initial state
    // Simple mode: no write / read gates. The state input is u = SinCosDense(d, d)(x) (unit
    // length: gate + normalization), and the state is read as is:
    //   state = a state + sqrt(1 - |a|^2) u,   x <- x + FFN(P(state + x))
    bool simple = false;
    // Simple mode: the input projection (in) and the output projection (P) are plain linear
    // Dense(d, d) layers with unit columns and no bias, instead of SinCosDense.
    bool linear_io = false;
    // FFN = SphereSwiGLU(d, ff) (nGPT: unit-column weights, learned scales, L2-normalized
    // output) instead of the SinCos FFN.
    bool swiglu_ffn = false;
};

// Complex-stream recurrent block. The stream x has d = 2 w numbers: w complex pairs (w real
// parts, then w imaginary parts). The state is w complex pairs, written and read pair by pair:
//   write = sigmoid(x . W_w + b)          [w]  one gate per pair
//   decay = sigmoid(x . W_r + b)          [w]  recurrence gate r
//   state = a state + sqrt(1 - |a|^2) (x * write),   a = exp(c r (-exp(nu) + i theta))
//   read  = state * sigmoid(state . W_o + b)          read gate from the state, per pair
//   x    <- x + FFN(P(read + x))
// P = SinCosDense(d, d), FFN = SinCosDense(d, ff) -> SinCosDense(ff, d), each with one
// learned temperature, so P and the FFN output are unit length. Weights are on the sphere
// (Riemannian Adam); the stream and the state are fp32 and not normalized. One residual add.
class PairRecurrentBlock final : public Layer {
public:
    PairRecurrentBlock(int d, PairRecurrentBlockOptions o = {});
    std::string type() const override { return "PairRecurrentBlock"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;
    void        reset_state() { state_ = Tensor(); }

private:
    int                       d_, w_;
    PairRecurrentBlockOptions o_;
    Dense *                   gate_w_ = nullptr, *gate_r_ = nullptr, *gate_o_ = nullptr;
    Layer*                    in_ = nullptr;  // simple mode
    Layer*                    proj_;
    Layer*                    ffn_;
    Parameter*                nu_    = nullptr;  // [w]
    Parameter*                theta_ = nullptr;  // [w]
    Tensor                    state_;
    Tensor                    x_, gw_, gr_, go_, v_, h0_, hs_;  // v_ = u in simple mode
};

}  // namespace ml
