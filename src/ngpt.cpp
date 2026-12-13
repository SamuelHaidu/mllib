#include "ml/ngpt.hpp"

#include <cmath>

#include "ml/ops.hpp"
#include "ml/profile.hpp"

namespace ml {

// ---- StreamUpdate ----------------------------------------------------------------------------

StreamUpdate::StreamUpdate(int d, float init_rate) {
    ML_CHECK(init_rate > 0 && init_rate < 1, "StreamUpdate: init_rate must be in (0, 1)");
    alpha_ = &add_param("alpha", {d}, Init::constant(std::log(init_rate / (1.0F - init_rate))));
}

void StreamUpdate::forward(const Tensor& h, const Tensor& y, Tensor& out, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    Tensor inv = ctx.ws->take({h.shape().outer()});
    ops::stream_update_fwd(h, y, alpha_->value, out, inv);
    if (ctx.training) {
        h_   = h;
        y_   = y;
        out_ = out;
        inv_ = inv;
    }
}

void StreamUpdate::backward(const Tensor& dout, Tensor& dh, Tensor& dy, Context& /*ctx*/) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(out_.defined(), "StreamUpdate::backward without a training forward");
    ops::stream_update_bwd(h_, y_, alpha_->value, out_, inv_, dout, dh, dy, alpha_->grad);
}

// ---- CausalSelfAttention ---------------------------------------------------------------------

CausalSelfAttention::CausalSelfAttention(int d, AttentionOptions o)
    : d_(d),
      heads_(o.heads),
      window_(o.window) {
    ML_CHECK(
        o.heads > 0 && d % (2 * o.heads) == 0,
        "CausalSelfAttention: d must split into heads of pairs"
    );
    ML_CHECK(o.window >= 0, "CausalSelfAttention: window must be >= 0");
    const int     dh = d / o.heads;
    SinCosOptions qk;
    qk.groups     = o.heads;
    qk.rope       = true;
    qk.rope_theta = o.rope_theta;
    SinCosOptions v;
    v.groups = o.heads;
    q_       = &add_module<SinCosDense>("q", d, d, qk);
    k_       = &add_module<SinCosDense>("k", d, d, qk);
    v_       = &add_module<SinCosDense>("v", d, d, v);
    o_       = &add_module<SinCosDense>("o", d, d);
    const int keys =
        o.window > 0 && (o.context == 0 || o.window < o.context) ? o.window : o.context;
    const float tau0 = o.tau > 0  ? o.tau
                       : keys > 0 ? adacos_scale(keys)
                                  : std::sqrt(static_cast<float>(dh));
    tau_             = &add_param("tau", {o.heads}, Init::constant(tau0));
    if (o.second_query) {
        q2_   = &add_module<SinCosDense>("q2", d, d, qk);
        o2_   = &add_module<SinCosDense>("o2", d, d);
        tau2_ = &add_param("tau2", {o.heads}, Init::constant(tau0));
    }
}

void CausalSelfAttention::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_CHECK(q2_ == nullptr, "CausalSelfAttention: second_query needs forward2");
    Tensor none;
    forward2(x, y, none, ctx);
}

void CausalSelfAttention::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    backward2(dy, Tensor(), dx, ctx);
}

namespace {
// Attention of q over (k, v), heads concatenated and L2-normalized, then the output projection.
struct Head {
    Tensor probs, unit, inv;
};
Head attend(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& tau,
    int           heads,
    int           window,
    SinCosDense&  out,
    Tensor&       y,
    Context&      ctx
) {
    const Shape& s = q.shape();
    Tensor       a = ctx.ws->take(s);
    Head         r;
    r.probs = ctx.ws->take({s[0], heads, s[1], window > 0 ? window : s[1]});  // banded if windowed
    ops::attention_fwd(q, k, v, tau, a, r.probs, window);
    r.unit = ctx.ws->take(s);  // heads concatenated: norm up to sqrt(H) -> unit
    r.inv  = ctx.ws->take({s[0] * s[1]});
    ops::normalize_rows_fwd(a, r.unit, r.inv);
    out.forward(r.unit, y, ctx);
    return r;
}
}  // namespace

void CausalSelfAttention::forward2(const Tensor& x, Tensor& y, Tensor& y2, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    ML_CHECK(
        s.rank() == 3 && s[2] == d_,
        "CausalSelfAttention: expected [B, T, " + std::to_string(d_) + "], got " + s.str()
    );
    ML_CHECK((q2_ != nullptr) == y2.defined(), "CausalSelfAttention: y2 iff second_query");
    const Tensor q = (*q_)(x, ctx);
    const Tensor k = (*k_)(x, ctx);
    const Tensor v = (*v_)(x, ctx);
    const Head   h = attend(q, k, v, tau_->value, heads_, window_, *o_, y, ctx);
    Head         h2;
    Tensor       q2;
    if (q2_ != nullptr) {
        q2 = (*q2_)(x, ctx);
        h2 = attend(q2, k, v, tau2_->value, heads_, window_, *o2_, y2, ctx);
    }
    if (ctx.training) {
        x_shape_ = s;
        q_out_   = q;
        k_out_   = k;
        v_out_   = v;
        probs_   = h.probs;
        a_unit_  = h.unit;
        a_inv_   = h.inv;
        q2_out_  = q2;
        probs2_  = h2.probs;
        a2_unit_ = h2.unit;
        a2_inv_  = h2.inv;
    }
}

void CausalSelfAttention::backward2(const Tensor& dy, const Tensor& dy2, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(probs_.defined(), "CausalSelfAttention::backward without a training forward");
    ML_CHECK((q2_ != nullptr) == dy2.defined(), "CausalSelfAttention: dy2 iff second_query");
    Tensor da_unit = ctx.ws->take(x_shape_);
    o_->backward(dy, da_unit, ctx);
    Tensor da = ctx.ws->take(x_shape_);
    ops::normalize_rows_bwd(a_unit_, a_inv_, da_unit, da);
    Tensor dq = ctx.ws->take(x_shape_);
    Tensor dk = ctx.ws->take(x_shape_);
    Tensor dv = ctx.ws->take(x_shape_);
    ops::attention_bwd(
        q_out_, k_out_, v_out_, tau_->value, probs_, da, dq, dk, dv, tau_->grad, window_
    );
    Tensor dq2;
    if (q2_ != nullptr) {
        o2_->backward(dy2, da_unit, ctx);
        ops::normalize_rows_bwd(a2_unit_, a2_inv_, da_unit, da);
        dq2        = ctx.ws->take(x_shape_);
        Tensor dk2 = ctx.ws->take(x_shape_);
        Tensor dv2 = ctx.ws->take(x_shape_);
        ops::attention_bwd(
            q2_out_, k_out_, v_out_, tau2_->value, probs2_, da, dq2, dk2, dv2, tau2_->grad, window_
        );
        ops::axpy(dk2, dk);
        ops::axpy(dv2, dv);
    }
    if (!dx.defined()) {
        Tensor none;
        q_->backward(dq, none, ctx);
        k_->backward(dk, none, ctx);
        v_->backward(dv, none, ctx);
        if (q2_ != nullptr) {
            q2_->backward(dq2, none, ctx);
        }
        return;
    }
    Tensor tmp = ctx.ws->take(x_shape_);
    q_->backward(dq, dx, ctx);
    k_->backward(dk, tmp, ctx);
    ops::axpy(tmp, dx);
    v_->backward(dv, tmp, ctx);
    ops::axpy(tmp, dx);
    if (q2_ != nullptr) {
        q2_->backward(dq2, tmp, ctx);
        ops::axpy(tmp, dx);
    }
}

// ---- NGPTBlock -------------------------------------------------------------------------------

NGPTBlock::NGPTBlock(int d, BlockOptions o) : ff_(o.ff > 0 ? o.ff : 4 * d), lru_(o.lru) {
    AttentionOptions ao = o.attention;
    ao.second_query     = lru_.enabled;
    attn_               = &add_module<CausalSelfAttention>("attn", d, ao);
    update_attn_        = &add_module<StreamUpdate>("update_attn", d, o.update_rate);
    if (lru_.enabled) {
        ML_CHECK(
            0 < lru_.r_min && lru_.r_min <= lru_.r_max && lru_.r_max < 1,
            "NGPTBlock: need 0 < lru.r_min <= lru.r_max < 1"
        );
        lff_ = lru_.ff > 0 ? lru_.ff : 4 * d;
        // nu = log(-log(lambda)): linear in nu = log-uniform timescales from r_min to r_max.
        const auto nu = [](float r) {
            return std::log(-std::log(r));
        };
        nu_         = &add_param("lru_nu", {d}, Init::linspace(nu(lru_.r_min), nu(lru_.r_max)));
        lru_read_   = &add_module<SinCosDense>("lru_read", d, d);
        lru_in_     = &add_module<SinCosDense>("lru_ffn_in", d, lff_);
        lru_out_    = &add_module<SinCosDense>("lru_ffn_out", lff_, d);
        update_lru_ = &add_module<StreamUpdate>("update_lru", d, o.update_rate);
    }
    ffn_in_     = &add_module<SinCosDense>("ffn_in", d, ff_);
    ffn_out_    = &add_module<SinCosDense>("ffn_out", ff_, d);
    update_ffn_ = &add_module<StreamUpdate>("update_ffn", d, o.update_rate);
}

void NGPTBlock::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    Tensor       a = ctx.ws->take(s);
    Tensor       a2;
    if (lru_.enabled) {
        a2 = ctx.ws->take(s);
    }
    attn_->forward2(x, a, a2, ctx);
    Tensor h1 = ctx.ws->take(s);
    update_attn_->forward(x, a, h1, ctx);  // h1 = normalize(x + ra (a - x))
    Tensor cur = h1;
    if (lru_.enabled) {
        const Shape bd{s[0], s[2]};
        Tensor      h0 = ctx.ws->take(bd);
        Tensor      hs = ctx.ws->take(s);
        if (lru_.carry && state_.defined() && state_.shape() == bd) {
            ops::copy(state_, h0);
        } else {
            ops::fill(h0, 0.0F);
        }
        if (lru_.carry) {
            if (!state_.defined() || !(state_.shape() == bd)) {
                state_ = Tensor::zeros(bd, DType::F32, x.device());
            }
            ops::lru_fwd(a2, nu_->value, h0, hs, state_);  // state_ = last state (detached)
        } else {
            Tensor last = ctx.ws->take(bd);
            ops::lru_fwd(a2, nu_->value, h0, hs, last);
        }
        const Tensor f2 = (*lru_out_)((*lru_in_)((*lru_read_)(hs, ctx), ctx), ctx);
        Tensor       h2 = ctx.ws->take(s);
        update_lru_->forward(h1, f2, h2, ctx);  // h2 = normalize(h1 + rl (f2 - h1))
        cur = h2;
        if (ctx.training) {
            a2_ = a2;
            h0_ = h0;
            hs_ = hs;
        }
    }
    const Tensor f = (*ffn_out_)((*ffn_in_)(cur, ctx), ctx);
    update_ffn_->forward(cur, f, y, ctx);  // y = normalize(cur + rm (f - cur))
    if (ctx.training) {
        x_shape_ = s;
    }
}

void NGPTBlock::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    // feed-forward half
    Tensor dcur = ctx.ws->take(x_shape_);
    Tensor df   = ctx.ws->take(x_shape_);
    update_ffn_->backward(dy, dcur, df, ctx);
    Tensor dmid = ctx.ws->take(x_shape_.with_last(ff_));
    ffn_out_->backward(df, dmid, ctx);
    Tensor tmp = ctx.ws->take(x_shape_);
    ffn_in_->backward(dmid, tmp, ctx);
    ops::axpy(tmp, dcur);
    // LRU sidecar
    Tensor dh1 = dcur;
    Tensor da2;
    if (lru_.enabled) {
        dh1        = ctx.ws->take(x_shape_);
        Tensor df2 = ctx.ws->take(x_shape_);
        update_lru_->backward(dcur, dh1, df2, ctx);
        Tensor dl = ctx.ws->take(x_shape_.with_last(lff_));
        lru_out_->backward(df2, dl, ctx);
        Tensor dr = ctx.ws->take(x_shape_);
        lru_in_->backward(dl, dr, ctx);
        Tensor dhs = ctx.ws->take(x_shape_);
        lru_read_->backward(dr, dhs, ctx);
        da2 = ctx.ws->take(x_shape_);
        ops::lru_bwd(a2_, nu_->value, h0_, hs_, dhs, da2, nu_->grad);
    }
    // attention half
    Tensor dxs = ctx.ws->take(x_shape_);
    Tensor da  = ctx.ws->take(x_shape_);
    update_attn_->backward(dh1, dxs, da, ctx);
    attn_->backward2(da, da2, tmp, ctx);
    if (dx.defined()) {
        ops::copy(dxs, dx);
        ops::axpy(tmp, dx);
    }
}

// ---- LRUBlock --------------------------------------------------------------------------------

LRUBlock::LRUBlock(int d, LRUBlockOptions o) : ff_(o.ff > 0 ? o.ff : 4 * d), o_(o) {
    ML_CHECK(
        0 < o.r_min && o.r_min <= o.r_max && o.r_max < 1, "LRUBlock: need 0 < r_min <= r_max < 1"
    );
    const auto nu = [](float r) {
        return std::log(-std::log(r));
    };
    in_      = &add_module<SinCosDense>("in", d, d);
    nu_      = &add_param("nu", {d}, Init::linspace(nu(o.r_min), nu(o.r_max)));
    read_    = &add_module<SinCosDense>("read", d, d);
    ffn_in_  = &add_module<SinCosDense>("ffn_in", d, ff_);
    ffn_out_ = &add_module<SinCosDense>("ffn_out", ff_, d);
    update_  = &add_module<StreamUpdate>("update", d, o.update_rate);
}

void LRUBlock::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    ML_CHECK(s.rank() == 3, "LRUBlock: expected [B, T, d], got " + s.str());
    const Shape  bd{s[0], s[2]};
    const Tensor u  = (*in_)(x, ctx);
    Tensor       h0 = ctx.ws->take(bd);
    Tensor       hs = ctx.ws->take(s);
    if (o_.carry && state_.defined() && state_.shape() == bd) {
        ops::copy(state_, h0);
    } else {
        ops::fill(h0, 0.0F);
    }
    if (o_.carry) {
        if (!state_.defined() || !(state_.shape() == bd)) {
            state_ = Tensor::zeros(bd, DType::F32, x.device());
        }
        ops::lru_fwd(u, nu_->value, h0, hs, state_);
    } else {
        Tensor last = ctx.ws->take(bd);
        ops::lru_fwd(u, nu_->value, h0, hs, last);
    }
    const Tensor f = (*ffn_out_)((*ffn_in_)((*read_)(hs, ctx), ctx), ctx);
    update_->forward(x, f, y, ctx);  // y = normalize(x + r (f - x))
    if (ctx.training) {
        x_shape_ = s;
        u_       = u;
        h0_      = h0;
        hs_      = hs;
    }
}

void LRUBlock::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(hs_.defined(), "LRUBlock::backward without a training forward");
    Tensor dxs = ctx.ws->take(x_shape_);
    Tensor df  = ctx.ws->take(x_shape_);
    update_->backward(dy, dxs, df, ctx);
    Tensor dmid = ctx.ws->take(x_shape_.with_last(ff_));
    ffn_out_->backward(df, dmid, ctx);
    Tensor dr = ctx.ws->take(x_shape_);
    ffn_in_->backward(dmid, dr, ctx);
    Tensor dhs = ctx.ws->take(x_shape_);
    read_->backward(dr, dhs, ctx);
    Tensor du = ctx.ws->take(x_shape_);
    ops::lru_bwd(u_, nu_->value, h0_, hs_, dhs, du, nu_->grad);
    if (!dx.defined()) {
        Tensor none;
        in_->backward(du, none, ctx);
        return;
    }
    in_->backward(du, dx, ctx);
    ops::axpy(dxs, dx);
}

// ---- RGLRUBlock ------------------------------------------------------------------------------

RGLRUBlock::RGLRUBlock(int d, RGLRUBlockOptions o) : ff_(o.ff > 0 ? o.ff : 4 * d), o_(o) {
    ML_CHECK(
        0 < o.r_min && o.r_min <= o.r_max && o.r_max < 1 && o.c > 0,
        "RGLRUBlock: need 0 < r_min <= r_max < 1 and c > 0"
    );
    // lambda^c = r  <=>  nu = log(-log(r) / c)
    const auto nu = [&o](float r) {
        return std::log(-std::log(r) / o.c);
    };
    in_      = &add_module<SinCosDense>("in", d, d);
    gate_i_  = &add_module<Dense>("gate_i", d, d);
    gate_r_  = &add_module<Dense>("gate_r", d, d);
    gate_o_  = &add_module<Dense>("gate_o", d, d);
    nu_      = &add_param("nu", {d}, Init::linspace(nu(o.r_min), nu(o.r_max)));
    read_    = &add_module<SinCosDense>("read", d, d);
    ffn_in_  = &add_module<SinCosDense>("ffn_in", d, ff_);
    ffn_out_ = &add_module<SinCosDense>("ffn_out", ff_, d);
    update_  = &add_module<StreamUpdate>("update", d, o.update_rate);
}

void RGLRUBlock::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    ML_CHECK(s.rank() == 3, "RGLRUBlock: expected [B, T, d], got " + s.str());
    const Shape  bd{s[0], s[2]};
    const Tensor u    = (*in_)(x, ctx);
    const auto   gate = [&](Dense& dense) {
        Tensor pre = (dense)(x, ctx);
        Tensor g   = ctx.ws->take(s);
        ops::sigmoid_fwd(pre, g);
        return g;
    };
    const Tensor gi = gate(*gate_i_);
    const Tensor gr = gate(*gate_r_);
    const Tensor go = gate(*gate_o_);
    Tensor       v  = ctx.ws->take(s);
    ops::mul(gi, u, v);
    Tensor h0 = ctx.ws->take(bd);
    Tensor hs = ctx.ws->take(s);
    if (o_.carry && state_.defined() && state_.shape() == bd) {
        ops::copy(state_, h0);
    } else {
        ops::fill(h0, 0.0F);
    }
    if (o_.carry) {
        if (!state_.defined() || !(state_.shape() == bd)) {
            state_ = Tensor::zeros(bd, DType::F32, x.device());
        }
        ops::rglru_fwd(v, gr, nu_->value, h0, hs, state_, o_.c);
    } else {
        Tensor last = ctx.ws->take(bd);
        ops::rglru_fwd(v, gr, nu_->value, h0, hs, last, o_.c);
    }
    Tensor z = ctx.ws->take(s);
    ops::mul(hs, go, z);  // read gate
    const Tensor f = (*ffn_out_)((*ffn_in_)((*read_)(z, ctx), ctx), ctx);
    update_->forward(x, f, y, ctx);
    if (ctx.training) {
        x_shape_ = s;
        u_       = u;
        i_       = gi;
        r_       = gr;
        o_gate_  = go;
        v_       = v;
        h0_      = h0;
        hs_      = hs;
    }
}

void RGLRUBlock::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(hs_.defined(), "RGLRUBlock::backward without a training forward");
    const Shape& s   = x_shape_;
    Tensor       dxs = ctx.ws->take(s);
    Tensor       df  = ctx.ws->take(s);
    update_->backward(dy, dxs, df, ctx);
    Tensor dmid = ctx.ws->take(s.with_last(ff_));
    ffn_out_->backward(df, dmid, ctx);
    Tensor dr = ctx.ws->take(s);
    ffn_in_->backward(dmid, dr, ctx);
    Tensor dz = ctx.ws->take(s);
    read_->backward(dr, dz, ctx);
    Tensor dhs = ctx.ws->take(s);
    ops::mul(dz, o_gate_, dhs);  // z = hs * o
    Tensor dgo = ctx.ws->take(s);
    ops::mul(dz, hs_, dgo);
    Tensor dv  = ctx.ws->take(s);
    Tensor dgr = ctx.ws->take(s);
    ops::rglru_bwd(v_, r_, nu_->value, h0_, hs_, dhs, dv, dgr, nu_->grad, o_.c);
    Tensor du = ctx.ws->take(s);
    ops::mul(dv, i_, du);  // v = i * u
    Tensor dgi = ctx.ws->take(s);
    ops::mul(dv, u_, dgi);
    Tensor tmp = ctx.ws->take(s);
    // gates: through the sigmoid, then the Dense layers; input branch through `in`
    const auto gate_bwd = [&](Dense& dense, const Tensor& g, const Tensor& dg, bool first) {
        Tensor dpre = ctx.ws->take(s);
        ops::sigmoid_bwd(g, dg, dpre);
        if (!dx.defined()) {
            Tensor none;
            dense.backward(dpre, none, ctx);
            return;
        }
        dense.backward(dpre, first ? dx : tmp, ctx);
        if (!first) {
            ops::axpy(tmp, dx);
        }
    };
    gate_bwd(*gate_i_, i_, dgi, true);
    gate_bwd(*gate_r_, r_, dgr, false);
    gate_bwd(*gate_o_, o_gate_, dgo, false);
    if (!dx.defined()) {
        Tensor none;
        in_->backward(du, none, ctx);
        return;
    }
    in_->backward(du, tmp, ctx);
    ops::axpy(tmp, dx);
    ops::axpy(dxs, dx);
}

// ---- Readout ---------------------------------------------------------------------------------

Readout::Readout(int d, int vocab, float init_scale) : d_(d), vocab_(vocab) {
    w_ = &add_param("weight", {vocab, d}, Init::sphere(), Manifold::SphereRows);
    scale_ =
        &add_param("scale", {1}, Init::constant(init_scale > 0 ? init_scale : adacos_scale(vocab)));
}

void Readout::forward(const Tensor& h, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ML_CHECK(h.shape().inner() == d_, "Readout: input " + h.shape().str());
    Tensor c = ctx.ws->take(y.shape());
    ops::gemm(h, w_->value, c, false, /*tb=*/true);  // cos = h E^T
    ops::copy(c, y);
    ops::scale_by(y, scale_->value);
    if (ctx.training) {
        h_   = h;
        cos_ = c;
    }
}

void Readout::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(cos_.defined(), "Readout::backward without a training forward");
    Tensor dc = ctx.ws->take(dy.shape());
    ops::copy(dy, dc);
    ops::scale_by(dc, scale_->value);
    ops::dot_acc(dy, cos_, scale_->grad);
    ops::gemm(dc, h_, w_->grad, /*ta=*/true, false, /*acc=*/true);  // dE += dc^T h
    if (dx.defined()) {
        ops::gemm(dc, w_->value, dx);  // dh = dc E
    }
}

}  // namespace ml
