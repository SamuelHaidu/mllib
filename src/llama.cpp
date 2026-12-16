#include "ml/llama.hpp"

#include <cmath>

#include "ml/ops.hpp"
#include "ml/profile.hpp"

namespace ml {

namespace {
int llama_ff(int d) {  // same default as RecurrentBlock
    const int ff = (8 * d + 2) / 3;
    return ((ff + 31) / 32) * 32;
}
}  // namespace

LlamaBlock::LlamaBlock(int d, LlamaBlockOptions o) : d_(d), dh_(d / o.heads), o_(o), rng_(o.seed) {
    ML_CHECK(o.ffn_dropout >= 0 && o.ffn_dropout < 1, "LlamaBlock: ffn_dropout must be in [0, 1)");
    ML_CHECK(o.heads > 0 && d % o.heads == 0 && dh_ % 2 == 0, "LlamaBlock: d / heads must be even");
    const DenseOptions nobias{.bias = false};
    norm1_  = &add_module<RMSNorm>("norm1", d, o.eps);
    q_      = &add_module<Dense>("q", d, d, nobias);
    k_      = &add_module<Dense>("k", d, d, nobias);
    v_      = &add_module<Dense>("v", d, d, nobias);
    o_proj_ = &add_module<Dense>("o", d, d, nobias);
    if (o.ffn) {
        norm2_ = &add_module<RMSNorm>("norm2", d, o.eps);
        ffn_   = &add_module<SwiGLU>("ffn", d, o.ff > 0 ? o.ff : llama_ff(d));
    }
    scale_ =
        &add_param("scale", {o.heads}, Init::constant(1.0F / std::sqrt(static_cast<float>(dh_))));
    scale_->trainable = false;
}

void LlamaBlock::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    const Shape& s = x.shape();
    ML_CHECK(s.rank() == 3 && s[2] == d_, "LlamaBlock: expected [B, T, d], got " + s.str());
    const Tensor n = (*norm1_)(x, ctx);
    Tensor       q = (*q_)(n, ctx);
    Tensor       k = (*k_)(n, ctx);
    const Tensor v = (*v_)(n, ctx);
    ops::rope_fwd(q, q, o_.heads, o_.rope_theta);  // in place: one thread reads and writes a pair
    ops::rope_fwd(k, k, o_.heads, o_.rope_theta);
    const int window =
        o_.window >= s[1] ? 0 : o_.window;  // covers everything: full attention is faster
    Tensor probs = ctx.ws->take(ops::attention_probs_shape(s, o_.heads, window));
    Tensor att   = ctx.ws->take(s);
    ops::attention_fwd(q, k, v, scale_->value, att, probs, window);
    Tensor m = (*o_proj_)(att, ctx);
    if (ffn_ == nullptr) {
        ops::copy(m, y);
        ops::axpy(x, y);  // y = x + attention
    } else {
        Tensor x1 = m;     // nothing else reads the projection: the residual sum goes over it
        ops::axpy(x, x1);  // x1 = x + attention
        const Tensor n2 = (*norm2_)(x1, ctx);
        if (!(ctx.training && o_.ffn_dropout > 0)) {
            ffn_->forward(n2, y, ctx);  // straight into y: y = ffn + x1, no tensor of its own
            ops::axpy(x1, y);
        } else {
            Tensor f = (*ffn_)(n2, ctx);
            if (!keep_mask_ || !mask_.defined() || mask_.shape() != f.shape()) {
                Tensor      fresh = Tensor::empty(f.shape());
                const float keep  = 1.0F - o_.ffn_dropout;
                for (std::int64_t i = 0; i < fresh.numel(); ++i) {
                    fresh.f32()[i] = rng_.uniform() < keep ? 1.0F / keep : 0.0F;
                }
                mask_ = fresh.to(f.device());
            }
            Tensor dropped = ctx.ws->take(f.shape());
            ops::mul(f, mask_, dropped);
            f = dropped;
            ops::copy(x1, y);
            ops::axpy(f, y);  // y = x1 + ffn
        }
    }
    if (ctx.training) {
        x_shape_ = s;
        qr_      = q;
        kr_      = k;
        vv_      = v;
        probs_   = probs;
        att_     = att;
    }
}

void LlamaBlock::begin_decode(int B, int Tmax, Device dev) {
    kc_ = Tensor::zeros({B, Tmax, d_}, DType::F32, dev);
    vc_ = Tensor::zeros({B, Tmax, d_}, DType::F32, dev);
}

void LlamaBlock::step(const Tensor& x, Tensor& y, int t, Context& ctx) {
    ML_CHECK(kc_.defined(), "LlamaBlock::step: begin_decode() first");
    const Shape& s  = x.shape();
    const Tensor n  = (*norm1_)(x, ctx);
    const Tensor qp = (*q_)(n, ctx);
    const Tensor kp = (*k_)(n, ctx);
    const Tensor v  = (*v_)(n, ctx);
    Tensor       q  = ctx.ws->take(s);
    Tensor       k  = ctx.ws->take(s);
    ops::rope_fwd(qp, q, o_.heads, o_.rope_theta, t);
    ops::rope_fwd(kp, k, o_.heads, o_.rope_theta, t);
    ops::cache_write(k, kc_, t);
    ops::cache_write(v, vc_, t);
    Tensor att = ctx.ws->take(s);
    ops::attend_one(q, kc_, vc_, scale_->value, att, t, o_.window);
    const Tensor m = (*o_proj_)(att, ctx);
    ops::copy(m, y);
    ops::axpy(x, y);
    if (ffn_ != nullptr) {
        const Tensor f = (*ffn_)((*norm2_)(y, ctx), ctx);
        ops::axpy(f, y);
    }
}

void LlamaBlock::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(probs_.defined(), "LlamaBlock::backward without a training forward");
    const Shape& s = x_shape_;
    // feed-forward branch: dx1 = dy + norm2'(ffn'(dy))
    // Each half rewinds the workspace: its temporaries are dead once its gradient is out.
    Tensor dx1 = dy;
    if (ffn_ != nullptr) {
        dx1                        = ctx.ws->take(s);
        const Workspace::Mark half = ctx.ws->mark();
        Tensor                dn2  = ctx.ws->take(s);
        Tensor                df   = dy;
        if (o_.ffn_dropout > 0) {
            df = ctx.ws->take(s);
            ops::mul(dy, mask_, df);
        }
        ffn_->backward(df, dn2, ctx);
        norm2_->backward(dn2, dx1, ctx);
        ops::axpy(dy, dx1);
        ctx.ws->rewind(half);
    }
    // attention branch
    const Workspace::Mark half = ctx.ws->mark();
    Tensor                datt = ctx.ws->take(s);
    o_proj_->backward(dx1, datt, ctx);
    Tensor dq = ctx.ws->take(s), dk = ctx.ws->take(s), dv = ctx.ws->take(s);
    // scale is frozen; its gradient is still kept (the optimizer skips it)
    ops::attention_bwd(
        qr_,
        kr_,
        vv_,
        scale_->value,
        probs_,
        datt,
        dq,
        dk,
        dv,
        scale_->grad,
        o_.window >= s[1] ? 0 : o_.window
    );
    ops::rope_bwd(dq, dq, o_.heads, o_.rope_theta);  // in place, as in forward
    ops::rope_bwd(dk, dk, o_.heads, o_.rope_theta);
    Tensor dn  = datt;  // datt and dq are done with: reused (in-order queue)
    Tensor tmp = dq;
    q_->backward(dq, dn, ctx);
    k_->backward(dk, tmp, ctx);
    ops::axpy(tmp, dn);
    v_->backward(dv, tmp, ctx);
    ops::axpy(tmp, dn);
    if (!dx.defined()) {
        Tensor none;
        norm1_->backward(dn, none, ctx);
        ctx.ws->rewind(half);
        return;
    }
    norm1_->backward(dn, dx, ctx);
    ops::axpy(dx1, dx);
    ctx.ws->rewind(half);
}

}  // namespace ml
