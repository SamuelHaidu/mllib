#include "ml/layers.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "ml/ops.hpp"
#include "ml/profile.hpp"

namespace ml {

// ---- Dense -----------------------------------------------------------------------------------

Dense::Dense(int in, int out, DenseOptions o) : in_(in), out_(out), caller_bias_(o.caller_bias) {
    const float std  = o.init_std > 0 ? o.init_std : 1.0F / std::sqrt(static_cast<float>(in));
    const Init  init = o.manifold == Manifold::Euclidean ? Init::normal(std) : Init::sphere();
    w_ = &add_param("weight", {in, out}, init, o.manifold, o.manifold == Manifold::Euclidean);
    if (o.bias) {
        b_ = &add_param("bias", {out}, Init::zeros());
    }
}

Shape Dense::output_shape(const Shape& in) const {
    ML_CHECK(
        in.inner() == in_,
        "Dense(" + std::to_string(in_) + ", " + std::to_string(out_) + "): input " + in.str()
    );
    return in.with_last(out_);
}

void Dense::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ops::gemm(x, w_->value, y);
    if (b_ != nullptr && !caller_bias_) {
        ops::add_row_vector(y, b_->value);
    }
    if (ctx.training) {
        x_ = x;
    }
}

void Dense::backward(const Tensor& dy, Tensor& dx, Context& /*ctx*/) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(x_.defined(), "Dense::backward without a training forward");
    if (w_->trainable) {  // a frozen weight needs no gradient
        ops::gemm(x_, dy, w_->grad, /*ta=*/true, /*tb=*/false, /*acc=*/true);  // dW += x^T dy
    }
    if (b_ != nullptr && !caller_bias_) {
        ops::col_sums(dy, b_->grad);  // db += sum_rows dy
    }
    if (dx.defined()) {
        ops::gemm(dy, w_->value, dx, false, /*tb=*/true);  // dx = dy W^T
    }
}

// ---- GELU ------------------------------------------------------------------------------------

void GELU::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ops::gelu_fwd(x, y);
    if (ctx.training) {
        x_ = x;
    }
}

void GELU::backward(const Tensor& dy, Tensor& dx, Context& /*ctx*/) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(x_.defined(), "GELU::backward without a training forward");
    ops::gelu_bwd(x_, dy, dx);
}

// ---- Sigmoid ---------------------------------------------------------------------------------

void Sigmoid::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ops::sigmoid_fwd(x, y);
    if (ctx.training) {
        y_ = y;
    }
}

void Sigmoid::backward(const Tensor& dy, Tensor& dx, Context& /*ctx*/) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(y_.defined(), "Sigmoid::backward without a training forward");
    ops::sigmoid_bwd(y_, dy, dx);
}

// ---- Embedding -------------------------------------------------------------------------------

Embedding::Embedding(int vocab, int d, Manifold m) : d_(d) {
    ML_CHECK(m != Manifold::SphereCols, "Embedding: rows on the sphere or Euclidean");
    w_ = &add_param(
        "weight", {vocab, d}, m == Manifold::Euclidean ? Init::normal(1.0F) : Init::sphere(), m
    );
}

void Embedding::forward(const Tensor& ids, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ops::embedding_fwd(ids, w_->value, y);
    if (ctx.training) {
        ids_ = ids;
    }
}

void Embedding::backward(const Tensor& dy, Tensor& /*dx*/, Context& /*ctx*/) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(ids_.defined(), "Embedding::backward without a training forward");
    ops::embedding_bwd(ids_, dy, w_->grad);
}

// ---- SinCosDense -----------------------------------------------------------------------------

float adacos_scale(int classes) {
    return std::max(1.0F, std::sqrt(2.0F) * std::log(static_cast<float>(std::max(classes - 1, 1))));
}

SinCosDense::SinCosDense(int in, int out, SinCosOptions o) : in_(in), out_(out), o_(o) {
    ML_CHECK(
        o.groups > 0 && out % (2 * o.groups) == 0,
        "SinCosDense: out " + std::to_string(out) + " must split into " + std::to_string(o.groups)
            + " groups of sin / cos pairs"
    );
    // At init cos_t is close to 0, so t ~ softplus(0) + softplus(b) = ln 2 + softplus(b):
    // softplus(b) = target - ln 2, b = ln(expm1(target - ln 2)).
    const int   pairs  = out / (2 * o.groups);
    const float target = o.temp > 0 ? o.temp : adacos_scale(pairs);
    const float floor  = std::max(target - std::log(2.0F), 0.05F);
    w_                 = &add_param("weight", {in, out}, Init::sphere(), Manifold::SphereCols);
    if (!o.input_temp) {  // t = softplus(b), b = ln(expm1(target)) so t starts at target
        temp_b_ = &add_param("temp_bias", {o.groups}, Init::constant(std::log(std::expm1(target))));
        kappa_  = &add_param("kappa", {o.groups}, Init::constant(o.kappa));
        return;
    }
    temp_w_ = &add_param("temp_weight", {in, o.groups}, Init::sphere(), Manifold::SphereCols);
    temp_g_ = &add_param("temp_gain", {o.groups}, Init::constant(1.0F));
    temp_b_ = &add_param("temp_bias", {o.groups}, Init::constant(std::log(std::expm1(floor))));
    kappa_  = &add_param("kappa", {o.groups}, Init::constant(o.kappa));
}

Shape SinCosDense::output_shape(const Shape& in) const {
    ML_CHECK(
        in.inner() == in_,
        "SinCosDense(" + std::to_string(in_) + ", " + std::to_string(out_) + "): input " + in.str()
    );
    return in.with_last(out_);
}

void SinCosDense::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ML_CHECK(ctx.ws != nullptr, "SinCosDense needs a workspace");
    Tensor z = ctx.ws->take(x.shape().with_last(out_));
    Tensor c = ctx.ws->take(x.shape().with_last(o_.groups));
    Tensor u = ctx.ws->take(c.shape());
    Tensor t = ctx.ws->take(c.shape());
    ops::gemm(x, w_->value, z);  // z = x W
    if (o_.input_temp) {
        ops::gemm(x, temp_w_->value, c);  // cos_t = x w_t
        // t = softplus(g cos_t) + softplus(b)
        ops::temperature_fwd(c, temp_g_->value, temp_b_->value, u, t);
    } else {
        Tensor sb = ctx.ws->take({o_.groups});
        ops::softplus_fwd(temp_b_->value, sb);
        ops::fill(t, 0.0F);
        ops::add_row_vector(t, sb);  // same t for every row
    }
    ops::sincos_fwd(z, t, kappa_->value, y, o_.groups, o_.rope, o_.rope_theta);
    if (ctx.training) {
        x_ = x;
        z_ = z;
        c_ = c;
        u_ = u;
        t_ = t;
        y_ = y;
    }
}

void SinCosDense::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(x_.defined(), "SinCosDense::backward without a training forward");
    Tensor dz = ctx.ws->take(z_.shape());
    Tensor dt = ctx.ws->take(t_.shape());
    Tensor dc = ctx.ws->take(u_.shape());
    ops::sincos_bwd(z_, t_, kappa_->value, y_, dy, dz, dt, kappa_->grad, o_.groups);
    if (!o_.input_temp) {  // db += sigmoid(b) sum_rows dt
        Tensor db = ctx.ws->take({o_.groups});
        Tensor sg = ctx.ws->take({o_.groups});
        ops::fill(db, 0.0F);
        ops::col_sums(dt, db);
        ops::sigmoid_fwd(temp_b_->value, sg);
        ops::mul(db, sg, db);
        ops::axpy(db, temp_b_->grad);
        ops::gemm(x_, dz, w_->grad, /*ta=*/true, false, /*acc=*/true);  // dW += x^T dz
        if (dx.defined()) {
            ops::gemm(dz, w_->value, dx, false, /*tb=*/true);  // dx = dz W^T
        }
        return;
    }
    // dcos = dt s(u) g; dg += sum_rows dt s(u) cos_t; db += s(b) sum_rows dt
    ops::temperature_bwd(
        c_, u_, temp_g_->value, temp_b_->value, dt, dc, temp_g_->grad, temp_b_->grad
    );
    ops::gemm(x_, dz, w_->grad, /*ta=*/true, false, /*acc=*/true);       // dW   += x^T dz
    ops::gemm(x_, dc, temp_w_->grad, /*ta=*/true, false, /*acc=*/true);  // dw_t += x^T dcos
    if (dx.defined()) {
        ops::gemm(dz, w_->value, dx, false, /*tb=*/true);                     // dx = dz W^T
        ops::gemm(dc, temp_w_->value, dx, false, /*tb=*/true, /*acc=*/true);  //  + dcos w_t^T
    }
}

// ---- RMSNorm ---------------------------------------------------------------------------------

RMSNorm::RMSNorm(int d, float eps) : d_(d), eps_(eps) {
    w_ = &add_param("weight", {d}, Init::constant(1.0F));
}

void RMSNorm::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ML_CHECK(x.shape().inner() == d_, "RMSNorm: input " + x.shape().str());
    Tensor inv = ctx.ws->take({x.shape().outer()});
    ops::rmsnorm_fwd(x, w_->value, y, inv, eps_);
    if (ctx.training) {
        x_   = x;
        inv_ = inv;
    }
}

void RMSNorm::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(x_.defined(), "RMSNorm::backward without a training forward");
    if (dx.defined()) {
        ops::rmsnorm_bwd(x_, w_->value, inv_, dy, dx, w_->grad);
        return;
    }
    Tensor scratch = ctx.ws->take(x_.shape());
    ops::rmsnorm_bwd(x_, w_->value, inv_, dy, scratch, w_->grad);
}

// ---- SwiGLU ----------------------------------------------------------------------------------

SwiGLU::SwiGLU(int d, int ff, int out, bool out_bias) : ff_(ff), out_(out > 0 ? out : d) {
    gate_up_ = &add_module<Dense>("gate_up", d, 2 * ff, DenseOptions{.bias = false});
    down_    = &add_module<Dense>("down", ff, out_, DenseOptions{.bias = out_bias});
}

void SwiGLU::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Tensor z = (*gate_up_)(x, ctx);
    Tensor       a = ctx.ws->take(x.shape().with_last(ff_));
    ops::swiglu_fwd(z, a);
    down_->forward(a, y, ctx);
    if (ctx.training) {
        z_       = z;
        x_shape_ = x.shape();
    }
}

void SwiGLU::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(z_.defined(), "SwiGLU::backward without a training forward");
    const Workspace::Mark start = ctx.ws->mark();  // da and dz end here
    Tensor                da    = ctx.ws->take(x_shape_.with_last(ff_));
    down_->backward(dy, da, ctx);
    Tensor dz = z_;  // in place: nothing reads z after this (one backward per forward)
    ops::swiglu_bwd(z_, da, dz);
    gate_up_->backward(dz, dx, ctx);
    ctx.ws->rewind(start);
}

// ---- SphereSwiGLU ----------------------------------------------------------------------------

SphereSwiGLU::SphereSwiGLU(int d, int ff) : d_(d), ff_(ff) {
    const DenseOptions sphere{.bias = false, .manifold = Manifold::SphereCols};
    gate_up_ = &add_module<Dense>("gate_up", d, 2 * ff, sphere);
    down_    = &add_module<Dense>("down", ff, d, sphere);
    scale_   = &add_param("scale", {2 * ff}, Init::constant(1.0F));
}

void SphereSwiGLU::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    if (!k_.defined() || !(k_.device() == x.device())) {
        std::vector<float> k(static_cast<std::size_t>(2 * ff_), 1.0F);
        std::fill_n(k.begin(), ff_, std::sqrt(static_cast<float>(d_)));
        k_ = Tensor::from(k, {2 * ff_}).to(x.device());
    }
    const Tensor z    = (*gate_up_)(x, ctx);
    Tensor       mvec = ctx.ws->take({2 * ff_});
    ops::mul(scale_->value, k_, mvec);
    Tensor zs = ctx.ws->take(z.shape());
    ops::copy(z, zs);
    ops::mul_row_vector(zs, mvec);
    Tensor a = ctx.ws->take(x.shape().with_last(ff_));
    ops::swiglu_fwd(zs, a);
    const Tensor yr  = (*down_)(a, ctx);
    Tensor       inv = ctx.ws->take({x.shape().outer()});
    ops::normalize_rows_fwd(yr, y, inv);
    if (ctx.training) {
        z_       = z;
        zs_      = zs;
        mvec_    = mvec;
        y_       = y;
        inv_     = inv;
        x_shape_ = x.shape();
    }
}

void SphereSwiGLU::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(zs_.defined(), "SphereSwiGLU::backward without a training forward");
    Tensor dyr = ctx.ws->take(dy.shape());
    ops::normalize_rows_bwd(y_, inv_, dy, dyr);
    Tensor da = ctx.ws->take(x_shape_.with_last(ff_));
    down_->backward(dyr, da, ctx);
    Tensor dzs = ctx.ws->take(zs_.shape());
    ops::swiglu_bwd(zs_, da, dzs);
    Tensor ds = ctx.ws->take({2 * ff_});  // d scale = k sum_rows dzs z
    ops::fill(ds, 0.0F);
    ops::col_dots(dzs, z_, ds);
    ops::mul(ds, k_, ds);
    ops::axpy(ds, scale_->grad);
    ops::mul_row_vector(dzs, mvec_);  // dz = dzs * (s k)
    gate_up_->backward(dzs, dx, ctx);
}

// ---- SphereGELU ------------------------------------------------------------------------------

SphereGELU::SphereGELU(int d, int ff) : d_(d), ff_(ff) {
    const DenseOptions sphere{.bias = false, .manifold = Manifold::SphereCols};
    up_    = &add_module<Dense>("up", d, ff, sphere);
    down_  = &add_module<Dense>("down", ff, d, sphere);
    scale_ = &add_param("scale", {ff}, Init::constant(1.0F));
}

void SphereGELU::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const float  k    = std::sqrt(static_cast<float>(d_));
    const Tensor z    = (*up_)(x, ctx);
    Tensor       mvec = ctx.ws->take({ff_});
    ops::copy(scale_->value, mvec);
    ops::scale(mvec, k);
    Tensor zs = ctx.ws->take(z.shape());
    ops::copy(z, zs);
    ops::mul_row_vector(zs, mvec);
    Tensor a = ctx.ws->take(z.shape());
    ops::gelu_fwd(zs, a);
    const Tensor yr  = (*down_)(a, ctx);
    Tensor       inv = ctx.ws->take({x.shape().outer()});
    ops::normalize_rows_fwd(yr, y, inv);
    if (ctx.training) {
        z_       = z;
        zs_      = zs;
        y_       = y;
        inv_     = inv;
        x_shape_ = x.shape();
    }
}

void SphereGELU::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(zs_.defined(), "SphereGELU::backward without a training forward");
    const float k   = std::sqrt(static_cast<float>(d_));
    Tensor      dyr = ctx.ws->take(dy.shape());
    ops::normalize_rows_bwd(y_, inv_, dy, dyr);
    Tensor da = ctx.ws->take(zs_.shape());
    down_->backward(dyr, da, ctx);
    Tensor dzs = ctx.ws->take(zs_.shape());
    ops::gelu_bwd(zs_, da, dzs);
    Tensor ds = ctx.ws->take({ff_});  // d scale = k sum_rows dzs z
    ops::fill(ds, 0.0F);
    ops::col_dots(dzs, z_, ds);
    ops::axpy(ds, scale_->grad, k);
    Tensor mvec = ctx.ws->take({ff_});
    ops::copy(scale_->value, mvec);
    ops::scale(mvec, k);
    ops::mul_row_vector(dzs, mvec);  // dz = dzs * s k
    up_->backward(dzs, dx, ctx);
}

// ---- Sequential ------------------------------------------------------------------------------

Shape Sequential::output_shape(const Shape& in) const {
    Shape s = in;
    for (const Layer* l : layers_) {
        s = l->output_shape(s);
    }
    return s;
}

void Sequential::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().empty() ? "Sequential" : path().c_str(), "forward");
    ML_CHECK(!layers_.empty(), "empty Sequential");
    ML_CHECK(ctx.ws != nullptr, "Sequential needs a workspace");
    acts_.assign(1, x);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const bool last = i + 1 == layers_.size();
        Tensor     out  = last ? y : ctx.ws->take(layers_[i]->output_shape(acts_.back().shape()));
        layers_[i]->forward(acts_.back(), out, ctx);
        acts_.push_back(out);
    }
}

void Sequential::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().empty() ? "Sequential" : path().c_str(), "backward");
    Tensor g = dy;
    for (std::size_t i = layers_.size(); i-- > 0;) {
        Tensor gin;
        if (i > 0) {
            gin = ctx.ws->take(acts_[i].shape());
        } else {
            gin = dx;  // may be empty: first layer skips dx
        }
        const Workspace::Mark before = ctx.ws->mark();  // the layer's temporaries end with it
        layers_[i]->backward(g, gin, ctx);
        ctx.ws->rewind(before);
        g = gin;
    }
}

}  // namespace ml
