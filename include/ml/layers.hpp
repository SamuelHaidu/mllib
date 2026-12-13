#pragma once
// Layers. Each one owns a hand-written forward and backward. New layers follow the same
// pattern: declare parameters in the constructor, keep handles to what backward needs,
// call ops:: (or cpu:: kernels directly) in forward / backward, add a gradcheck test.

#include <string>
#include <vector>

#include "ml/module.hpp"

namespace ml {

struct DenseOptions {
    bool     bias     = true;
    Manifold manifold = Manifold::Euclidean;  // SphereCols for nGPT projections
    float    init_std = 0;                    // 0 = 1 / sqrt(in)
    // The caller adds bias() to the output and accumulates its gradient (a fused kernel does both).
    bool caller_bias = false;
};

// y = x W (+ b), W [in, out].
class Dense final : public Layer {
public:
    Dense(int in, int out, DenseOptions o = {});
    std::string type() const override { return "Dense"; }
    Shape       output_shape(const Shape& in) const override;
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

    Parameter& weight() { return *w_; }
    Parameter* bias() { return b_; }

private:
    int        in_, out_;
    Parameter* w_ = nullptr;
    Parameter* b_ = nullptr;
    bool       caller_bias_;
    Tensor     x_;  // saved input
};

// GELU (exact, erf form), elementwise.
class GELU final : public Layer {
public:
    std::string type() const override { return "GELU"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    Tensor x_;  // saved input
};

class Sigmoid final : public Layer {
public:
    std::string type() const override { return "Sigmoid"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    Tensor y_;  // saved output (the derivative only needs y)
};

// Token ids (I32, any shape) -> rows of a table: y [..., d]. By default the rows live on the
// unit sphere (nGPT); Manifold::Euclidean gives a plain table, init N(0, 1).
class Embedding final : public Layer {
public:
    Embedding(int vocab, int d, Manifold m = Manifold::SphereRows);
    std::string type() const override { return "Embedding"; }
    Shape       output_shape(const Shape& in) const override { return in.append(d_); }
    void        forward(const Tensor& ids, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;  // no dx (ids)

    Parameter& weight() { return *w_; }

private:
    int        d_;
    Parameter* w_ = nullptr;
    Tensor     ids_;
};

// AdaCos fixed scale (Zhang et al. 2019) for a softmax over cosine logits with `classes`
// classes: sqrt(2) ln(classes - 1), at least 1. Initializes every learned temperature.
float adacos_scale(int classes);

struct SinCosOptions {
    int   groups     = 1;         // unit-norm groups in the output (heads for q, k, v)
    bool  rope       = false;     // add the position phase to the angles (q, k); needs [B, T, d]
    float rope_theta = 10000.0F;  // phase of pair i = pos * rope_theta^(-i / P)
    float kappa      = 1.0F;      // initial angle gain
    float temp       = 0;         // initial temperature, 0 = adacos_scale(pairs per group)
    bool  input_temp = true;      // t from the input (below), or false: one learned t per group
};

// Projection onto the sphere, then the SinCos activation. With x a unit vector every dot
// product is a cosine:
//   z     = x W                         W [in, out] with unit columns
//   t     = softplus(g cos_t) + softplus(b),  cos_t = x w_t   w_t [in, groups] unit columns,
//                                                              g, b learned scalars per group
//   y_g   = [r sin(kappa pi z_a), r cos(kappa pi z_a)],  r = sqrt(softmax(t z_r))
// t > 0 is the sharpness of the radii (large: close to one-hot; small: uniform); softplus(b)
// is its floor. Every group of the output has unit norm: |y_g| = 1.
class SinCosDense final : public Layer {
public:
    SinCosDense(int in, int out, SinCosOptions o = {});
    std::string type() const override { return "SinCosDense"; }
    Shape       output_shape(const Shape& in) const override;
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    int           in_, out_;
    SinCosOptions o_;
    Parameter*    w_      = nullptr;  // [in, out], unit columns
    Parameter*    temp_w_ = nullptr;  // [in, groups], unit columns
    Parameter*    temp_g_ = nullptr;  // [groups] gain
    Parameter*    temp_b_ = nullptr;  // [groups] floor, before softplus
    Parameter*    kappa_  = nullptr;  // [groups]
    Tensor        x_, z_, c_, u_, t_, y_;
};

// RMSNorm over the last dim: y = x w / sqrt(mean(x^2) + eps), w [d] learned (init 1, no decay).
class RMSNorm final : public Layer {
public:
    explicit RMSNorm(int d, float eps = 1e-6F);
    std::string type() const override { return "RMSNorm"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    int        d_;
    float      eps_;
    Parameter* w_ = nullptr;
    Tensor     x_, inv_;
};

// SwiGLU feed-forward (Llama): y = down(silu(gate(x)) * up(x)), no biases. gate and up are one
// Dense(d, 2 ff) so the pair is a single GEMM.
class SwiGLU final : public Layer {
public:
    SwiGLU(int d, int ff, int out = 0, bool out_bias = false);  // out = 0: same as d
    std::string type() const override { return "SwiGLU"; }
    Shape       output_shape(const Shape& in) const override { return in.with_last(out_); }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    int    ff_, out_;
    Dense *gate_up_, *down_;
    Tensor z_;
    Shape  x_shape_;
};

// nGPT feed-forward: SwiGLU with unit-column weights (Riemannian Adam) and an L2-normalized
// output:  [g | u] = x W_gu,  g *= s_v sqrt(d),  u *= s_u,  y = normalize(W_down (silu(g) u)).
// s_u, s_v [ff] learned, init 1 (sqrt(d) restores the pre-activation scale that unit columns
// remove, as in the nGPT paper).
class SphereSwiGLU final : public Layer {
public:
    SphereSwiGLU(int d, int ff);
    std::string type() const override { return "SphereSwiGLU"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    int        d_, ff_;
    Dense *    gate_up_, *down_;
    Parameter* scale_ = nullptr;  // [2 ff]: s_v (gate) then s_u (up)
    Tensor     k_;                // constant [2 ff]: sqrt(d) then 1
    Tensor     z_, zs_, mvec_, y_, inv_;
    Shape      x_shape_;
};

// nGPT-style GELU feed-forward: unit-column weights, learned per-unit scale s (init 1) times
// sqrt(d) on the pre-activation, L2-normalized output:
//   y = normalize(W_down gelu(s sqrt(d) x W_up))
class SphereGELU final : public Layer {
public:
    SphereGELU(int d, int ff);
    std::string type() const override { return "SphereGELU"; }
    Shape       output_shape(const Shape& in) const override { return in; }
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    int        d_, ff_;
    Dense *    up_, *down_;
    Parameter* scale_ = nullptr;  // [ff]
    Tensor     z_, zs_, y_, inv_;
    Shape      x_shape_;
};

// Layers in order; backward in reverse. Intermediates come from the workspace.
class Sequential final : public Layer {
public:
    template <class M, class... Args>
    M& add(Args&&... args) {
        M& m = add_module<M>(std::to_string(layers_.size()), std::forward<Args>(args)...);
        layers_.push_back(&m);
        return m;
    }
    std::string type() const override { return "Sequential"; }
    Shape       output_shape(const Shape& in) const override;
    void        forward(const Tensor& x, Tensor& y, Context& ctx) override;
    void        backward(const Tensor& dy, Tensor& dx, Context& ctx) override;

private:
    std::vector<Layer*> layers_;
    std::vector<Tensor> acts_;  // inputs of every layer, saved in forward
};

}  // namespace ml
