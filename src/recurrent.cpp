#include "ml/recurrent.hpp"

#include "ml/ops.hpp"
#include "ml/profile.hpp"
#include "recurrent_state.hpp"

namespace ml {

namespace {
int default_ff(int d) {
    const int ff = (8 * d + 2) / 3;
    return ((ff + 31) / 32) * 32;
}
}  // namespace

RecurrentBlock::RecurrentBlock(int d, RecurrentBlockOptions o)
    : w_(o.width > 0 ? o.width : d),
      ws_(o.complex ? 2 * w_ : w_),
      o_(o) {
    ML_CHECK(
        0 < o.r_min && o.r_min <= o.r_max && o.r_max < 1 && o.c > 0,
        "RecurrentBlock: need 0 < r_min <= r_max < 1 and c > 0"
    );
    const int      ff = o.ff > 0 ? o.ff : default_ff(d);
    const Manifold m  = o.sphere ? Manifold::SphereCols : Manifold::Euclidean;
    // real: gated_rglru adds the biases of the gates
    const DenseOptions gate{.manifold = m, .caller_bias = !o.complex};
    if (!o.sphere) {
        norm1_ = &add_module<RMSNorm>("norm1", d, o.eps);
    }
    in_     = &add_module<Dense>("in", d, ws_, DenseOptions{.bias = false, .manifold = m});
    gate_i_ = &add_module<Dense>("gate_i", d, ws_, gate);
    gate_r_ = &add_module<Dense>("gate_r", d, w_, gate);
    gate_o_ = &add_module<Dense>("gate_o", d, ws_, gate);
    nu_     = &add_param("nu", {w_}, decay_init(o.r_min, o.r_max, o.c));
    if (o.complex) {
        theta_ = &add_param("theta", {w_}, Init::linspace(0.0F, o.max_phase / o.c));
    }
    ML_CHECK(!o.sincos_out || o.sphere, "RecurrentBlock: sincos_out needs sphere");
    if (o.sincos_out) {
        out_ = &add_module<SinCosDense>("out", ws_, d, SinCosOptions{.input_temp = false});
    } else {
        out_ = &add_module<Dense>("out", ws_, d, DenseOptions{.bias = false, .manifold = m});
    }
    ML_CHECK(!o.bounded_stream || o.sphere, "RecurrentBlock: bounded_stream needs sphere");
    if (o.bounded_stream) {
        update1_ = &add_module<StreamUpdate>("update_mixer", d, o.update_rate);
        update2_ = &add_module<StreamUpdate>("update_ffn", d, o.update_rate);
    }
    if (o.sphere && o.gelu_ffn) {
        ffn_ = &add_module<SphereGELU>("ffn", d, ff);
    } else if (o.sphere && !o.sincos_ffn) {
        ffn_ = &add_module<SphereSwiGLU>("ffn", d, ff);
    } else if (o.sphere) {
        auto&               seq = add_module<Sequential>("ffn");
        const SinCosOptions fixed{.input_temp = false};  // one learned temperature per layer
        seq.add<SinCosDense>(d, ff, fixed);
        seq.add<SinCosDense>(ff, d, fixed);
        ffn_ = &seq;
    } else if (o.gelu_ffn) {
        norm2_    = &add_module<RMSNorm>("norm2", d, o.eps);
        auto& mlp = add_module<Sequential>("ffn");  // Dense -> GELU -> Dense, with biases
        mlp.add<Dense>(d, ff);
        mlp.add<GELU>();
        mlp.add<Dense>(ff, d);
        ffn_ = &mlp;
    } else {
        norm2_ = &add_module<RMSNorm>("norm2", d, o.eps);
        ffn_   = &add_module<SwiGLU>("ffn", d, ff);
    }
}

void RecurrentBlock::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    ML_CHECK(s.rank() == 3, "RecurrentBlock: expected [B, T, d], got " + s.str());
    const Shape  sw = s.with_last(ws_);
    const Shape  bs{s[0], ws_};
    const Tensor n     = norm1_ != nullptr ? (*norm1_)(x, ctx) : x;
    const Tensor u     = (*in_)(n, ctx);
    auto [h0, last]    = begin_state(state_, o_.carry, bs, x.device(), *ctx.ws);
    Tensor          hs = ctx.ws->take(sw);
    Tensor          z  = ctx.ws->take(sw);  // hs through the read gate
    ops::GatedRglru real;
    Tensor          gi, gr, go, v;
    if (o_.complex) {
        const auto gate = [&](Dense& dense, const Shape& shape) {
            Tensor pre = dense(n, ctx);
            Tensor g   = ctx.ws->take(shape);
            ops::sigmoid_fwd(pre, g);
            return g;
        };
        gi = gate(*gate_i_, sw);
        gr = gate(*gate_r_, s.with_last(w_));
        go = gate(*gate_o_, sw);
        v  = ctx.ws->take(sw);
        ops::mul(gi, u, v);
        ops::crglru_fwd(v, gr, nu_->value, theta_->value, h0, hs, last, o_.c);
        ops::mul(hs, go, z);
    } else {
        real = {
            .u  = u,
            .i  = (*gate_i_)(n, ctx),
            .r  = (*gate_r_)(n, ctx),
            .o  = (*gate_o_)(n, ctx),
            .bi = gate_i_->bias()->value,
            .br = gate_r_->bias()->value,
            .bo = gate_o_->bias()->value,
            .nu = nu_->value,
            .h0 = h0,
            .c  = o_.c
        };
        ops::gated_rglru_fwd(real, hs, last, z);
    }
    Tensor x1 = ctx.ws->take(s);
    Tensor mn, minv;
    if (update1_ != nullptr) {  // x1 = normalize(x + a1 (normalize(m) - x))
        const Tensor m = (*out_)(z, ctx);
        mn             = ctx.ws->take(s);
        minv           = ctx.ws->take({s.outer()});
        ops::normalize_rows_fwd(m, mn, minv);
        update1_->forward(x, mn, x1, ctx);
    } else {
        const Tensor m = (*out_)(z, ctx);  // own tensor: SinCosDense keeps its output
        ops::copy(m, x1);
        ops::axpy(x, x1);  // x1 = x + mixer
    }
    const Tensor f = (*ffn_)(norm2_ != nullptr ? (*norm2_)(x1, ctx) : x1, ctx);
    if (update2_ != nullptr) {  // FFN outputs are unit already
        update2_->forward(x1, f, y, ctx);
    } else {
        ops::copy(x1, y);
        ops::axpy(f, y);  // y = x1 + ffn
    }
    if (ctx.training) {
        x_shape_ = s;
        real_    = real;
        u_       = u;
        i_       = gi;
        r_       = gr;
        o_gate_  = go;
        v_       = v;
        h0_      = h0;
        hs_      = hs;
        mn_      = mn;
        minv_    = minv;
    }
}

void RecurrentBlock::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(hs_.defined(), "RecurrentBlock::backward without a training forward");
    const Shape& s  = x_shape_;
    const Shape  sw = s.with_last(ws_);
    // feed-forward branch: dx1 = dy + norm2'(ffn'(dy))
    Tensor dx1 = ctx.ws->take(s);
    if (update2_ != nullptr) {
        Tensor df = ctx.ws->take(s);
        update2_->backward(dy, dx1, df, ctx);
        Tensor tmp = ctx.ws->take(s);
        ffn_->backward(df, tmp, ctx);
        ops::axpy(tmp, dx1);
    } else if (norm2_ != nullptr) {
        Tensor dn2 = ctx.ws->take(s);
        ffn_->backward(dy, dn2, ctx);
        norm2_->backward(dn2, dx1, ctx);
    } else {
        ffn_->backward(dy, dx1, ctx);
    }
    if (update2_ == nullptr) {
        ops::axpy(dy, dx1);
    }
    // mixer branch: dres = gradient to x through the residual path, dm = to out's output
    Tensor dres = dx1, dm = dx1;
    if (update1_ != nullptr) {
        dres       = ctx.ws->take(s);
        Tensor dmn = ctx.ws->take(s);
        update1_->backward(dx1, dres, dmn, ctx);
        dm = ctx.ws->take(s);
        ops::normalize_rows_bwd(mn_, minv_, dmn, dm);
    }
    Tensor dz = ctx.ws->take(sw);
    out_->backward(dm, dz, ctx);
    // everything below reads n = norm1(x): sum the four input gradients into dn
    Tensor     dn       = ctx.ws->take(s);
    Tensor     tmp      = ctx.ws->take(s);
    const auto add_gate = [&](Dense& dense, const Tensor& dpre) {
        dense.backward(dpre, tmp, ctx);
        ops::axpy(tmp, dn);
    };
    if (o_.complex) {
        Tensor dhs = ctx.ws->take(sw);
        ops::mul(dz, o_gate_, dhs);  // z = hs * o
        Tensor dgo = ctx.ws->take(sw);
        ops::mul(dz, hs_, dgo);
        Tensor dv  = ctx.ws->take(sw);
        Tensor dgr = ctx.ws->take(s.with_last(w_));
        ops::crglru_bwd(
            v_, r_, nu_->value, theta_->value, h0_, hs_, dhs, dv, dgr, nu_->grad, theta_->grad, o_.c
        );
        Tensor du = ctx.ws->take(sw);
        ops::mul(dv, i_, du);  // v = i * u
        Tensor dgi = ctx.ws->take(sw);
        ops::mul(dv, u_, dgi);
        const auto through_sigmoid = [&](const Tensor& g, const Tensor& dg) {
            Tensor dpre = ctx.ws->take(dg.shape());
            ops::sigmoid_bwd(g, dg, dpre);
            return dpre;
        };
        in_->backward(du, dn, ctx);
        add_gate(*gate_i_, through_sigmoid(i_, dgi));
        add_gate(*gate_r_, through_sigmoid(r_, dgr));
        add_gate(*gate_o_, through_sigmoid(o_gate_, dgo));
    } else {
        // the gradients take the place of what they are gradients of, not needed any more
        ops::GatedRglruGrads grad{
            .u  = real_.u,
            .i  = real_.i,
            .r  = real_.r,
            .o  = real_.o,
            .bi = gate_i_->bias()->grad,
            .br = gate_r_->bias()->grad,
            .bo = gate_o_->bias()->grad,
            .nu = nu_->grad
        };
        ops::gated_rglru_bwd(real_, hs_, dz, grad);
        in_->backward(grad.u, dn, ctx);
        add_gate(*gate_i_, grad.i);
        add_gate(*gate_r_, grad.r);
        add_gate(*gate_o_, grad.o);
    }
    if (norm1_ == nullptr) {  // n = x
        if (dx.defined()) {
            ops::copy(dn, dx);
            ops::axpy(dres, dx);
        }
        return;
    }
    if (!dx.defined()) {
        Tensor none;
        norm1_->backward(dn, none, ctx);
        return;
    }
    norm1_->backward(dn, dx, ctx);
    ops::axpy(dres, dx);
}

// ---- PairRecurrentBlock ----------------------------------------------------------------------

PairRecurrentBlock::PairRecurrentBlock(int d, PairRecurrentBlockOptions o)
    : d_(d),
      w_(d / 2),
      o_(o) {
    ML_CHECK(d % 2 == 0, "PairRecurrentBlock: d must be even (complex pairs)");
    ML_CHECK(
        0 < o.r_min && o.r_min <= o.r_max && o.r_max < 1 && o.c > 0,
        "PairRecurrentBlock: need 0 < r_min <= r_max < 1 and c > 0"
    );
    const int           ff = o.ff > 0 ? o.ff : 2 * d;
    const DenseOptions  sphere{.manifold = Manifold::SphereCols};
    const SinCosOptions fixed{.input_temp = false};
    if (o.simple) {
        if (o.linear_io) {
            in_ = &add_module<Dense>(
                "in", d, d, DenseOptions{.bias = false, .manifold = Manifold::SphereCols}
            );
        } else {
            in_ = &add_module<SinCosDense>("in", d, d, fixed);
        }
    } else {
        gate_w_ = &add_module<Dense>("gate_write", d, w_, sphere);
    }
    gate_r_ = &add_module<Dense>("gate_decay", d, w_, sphere);
    if (!o.simple) {
        gate_o_ = &add_module<Dense>("gate_read", d, w_, sphere);
    }
    nu_    = &add_param("nu", {w_}, decay_init(o.r_min, o.r_max, o.c));
    theta_ = &add_param("theta", {w_}, Init::linspace(0.0F, o.max_phase / o.c));
    ML_CHECK(!o.linear_io || o.simple, "PairRecurrentBlock: linear_io needs simple");
    if (o.linear_io) {
        proj_ = &add_module<Dense>(
            "proj", d, d, DenseOptions{.bias = false, .manifold = Manifold::SphereCols}
        );
    } else {
        proj_ = &add_module<SinCosDense>("proj", d, d, fixed);
    }
    if (o.swiglu_ffn) {
        ffn_ = &add_module<SphereSwiGLU>("ffn", d, ff);
        return;
    }
    auto& seq = add_module<Sequential>("ffn");
    seq.add<SinCosDense>(d, ff, fixed);
    seq.add<SinCosDense>(ff, d, fixed);
    ffn_ = &seq;
}

void PairRecurrentBlock::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    ML_CHECK(s.rank() == 3 && s[2] == d_, "PairRecurrentBlock: expected [B, T, d], got " + s.str());
    const Shape sw = s.with_last(w_);
    const Shape bs{s[0], d_};
    const auto  gate = [&](Dense& dense, const Tensor& in) {
        Tensor pre = dense(in, ctx);
        Tensor g   = ctx.ws->take(sw);
        ops::sigmoid_fwd(pre, g);
        return g;
    };
    Tensor gw;
    Tensor v;
    if (o_.simple) {
        v = (*in_)(x, ctx);  // unit-length state input
    } else {
        gw = gate(*gate_w_, x);
        v  = ctx.ws->take(s);
        ops::pair_mul_fwd(x, gw, v);
    }
    const Tensor gr = gate(*gate_r_, x);
    auto [h0, last] = begin_state(state_, o_.carry, bs, x.device(), *ctx.ws);
    Tensor hs       = ctx.ws->take(s);
    ops::crglru_fwd(v, gr, nu_->value, theta_->value, h0, hs, last, o_.c);
    Tensor go;
    Tensor read = ctx.ws->take(s);
    if (o_.simple) {
        ops::copy(hs, read);
    } else {
        go = gate(*gate_o_, hs);
        ops::pair_mul_fwd(hs, go, read);
    }
    ops::axpy(x, read);  // read + x
    const Tensor f = (*ffn_)((*proj_)(read, ctx), ctx);
    ops::copy(x, y);
    ops::axpy(f, y);
    if (ctx.training) {
        x_  = x;
        gw_ = gw;
        gr_ = gr;
        go_ = go;
        v_  = v;
        h0_ = h0;
        hs_ = hs;
    }
}

void PairRecurrentBlock::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(hs_.defined(), "PairRecurrentBlock::backward without a training forward");
    const Shape& s  = x_.shape();
    const Shape  sw = s.with_last(w_);
    Tensor       dp = ctx.ws->take(s);
    ffn_->backward(dy, dp, ctx);
    Tensor ds = ctx.ws->take(s);  // gradient of read + x
    proj_->backward(dp, ds, ctx);
    Tensor tmp  = ctx.ws->take(s);
    Tensor dpre = ctx.ws->take(sw);
    Tensor dhs  = ds;
    if (!o_.simple) {  // read = hs * go (per pair); go = sigmoid(hs W_o + b)
        dhs        = ctx.ws->take(s);
        Tensor dgo = ctx.ws->take(sw);
        ops::pair_mul_bwd(hs_, go_, ds, dhs, dgo);
        ops::sigmoid_bwd(go_, dgo, dpre);
        gate_o_->backward(dpre, tmp, ctx);
        ops::axpy(tmp, dhs);
    }
    Tensor dv  = ctx.ws->take(s);
    Tensor dgr = ctx.ws->take(sw);
    ops::crglru_bwd(
        v_, gr_, nu_->value, theta_->value, h0_, hs_, dhs, dv, dgr, nu_->grad, theta_->grad, o_.c
    );
    // v = x * gw (per pair), or v = in(x) in simple mode
    Tensor dxv = ctx.ws->take(s);
    Tensor dgw = ctx.ws->take(sw);
    if (o_.simple) {
        in_->backward(dv, dxv, ctx);
    } else {
        ops::pair_mul_bwd(x_, gw_, dv, dxv, dgw);
    }
    const auto gate_bwd = [&](Dense& dense, const Tensor& g, const Tensor& dg, Tensor* acc) {
        ops::sigmoid_bwd(g, dg, dpre);
        if (acc == nullptr) {
            Tensor none;
            dense.backward(dpre, none, ctx);
            return;
        }
        dense.backward(dpre, tmp, ctx);
        ops::axpy(tmp, *acc);
    };
    if (!dx.defined()) {
        if (!o_.simple) {
            gate_bwd(*gate_w_, gw_, dgw, nullptr);
        }
        gate_bwd(*gate_r_, gr_, dgr, nullptr);
        return;
    }
    ops::copy(dy, dx);  // residual
    ops::axpy(ds, dx);  // read + x
    ops::axpy(dxv, dx);
    if (!o_.simple) {
        gate_bwd(*gate_w_, gw_, dgw, &dx);
    }
    gate_bwd(*gate_r_, gr_, dgr, &dx);
}

// ---- ComplexGateLRU --------------------------------------------------------------------------

ComplexGateLRU::ComplexGateLRU(int in, int w, bool append_input)
    : in_(in),
      w_(w),
      append_(append_input) {
    proj_ = &add_module<Dense>("proj", in, 4 * w);
}

Shape ComplexGateLRU::output_shape(const Shape& s) const {
    ML_CHECK(s.inner() == in_, "ComplexGateLRU: input " + s.str());
    return s.with_last(out_width());
}

void ComplexGateLRU::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    ML_CHECK(s.rank() == 3, "ComplexGateLRU: expected [B, T, in], got " + s.str());
    const Tensor p  = (*proj_)(x, ctx);
    Tensor       h0 = ctx.ws->take({s[0], 2 * w_});
    ops::fill(h0, 0.0F);
    Tensor h    = append_ ? ctx.ws->take(s.with_last(2 * w_)) : y;
    Tensor last = ctx.ws->take({s[0], 2 * w_});
    ops::cglru_fwd(p, h0, h, last);
    if (append_) {
        ops::concat_cols(h, x, y);
    }
    if (ctx.training) {
        p_       = p;
        h0_      = h0;
        h_       = h;
        x_shape_ = s;
    }
}

void ComplexGateLRU::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(p_.defined(), "ComplexGateLRU::backward without a training forward");
    Tensor dh = dy, dxa;
    if (append_) {
        dh  = ctx.ws->take(h_.shape());
        dxa = ctx.ws->take(x_shape_);
        ops::split_cols(dy, dh, dxa);
    }
    Tensor dp = ctx.ws->take(p_.shape());
    ops::cglru_bwd(p_, h0_, h_, dh, dp);
    proj_->backward(dp, dx, ctx);
    if (append_ && dx.defined()) {
        ops::axpy(dxa, dx);
    }
}

}  // namespace ml
