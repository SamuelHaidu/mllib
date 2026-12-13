#include "ml/moe.hpp"

#include <algorithm>
#include <cmath>

#include "ml/ops.hpp"
#include "ml/profile.hpp"

namespace ml {

namespace {
int moe_ff(int d) {
    const int ff = (8 * d + 2) / 3;
    return ((ff + 31) / 32) * 32;
}
}  // namespace

TopOneMoE::TopOneMoE(int d, MoEOptions o) : o_(o), rng_(o.seed) {
    ML_CHECK(o.target > 0 && o.target < 1, "TopOneMoE: target must be in (0, 1)");
    norm_r_               = &add_module<RMSNorm>("router_norm", d, o.eps);
    router_               = &add_module<Dense>("router", d, 2);
    load_bias_            = &add_param("load_bias", {2}, Init::zeros());
    load_bias_->trainable = false;
    norm_f_               = &add_module<RMSNorm>("norm", d, o.eps);
    ffn_                  = &add_module<SwiGLU>("ffn", d, o.ff > 0 ? o.ff : moe_ff(d));
}

void TopOneMoE::forward(const Tensor& x, Tensor& y, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "forward");
    ML_CHECK(block_ != nullptr, "TopOneMoE: set_block() before forward");
    const Shape&      s    = x.shape();
    const std::size_t rows = static_cast<std::size_t>(s.outer());
    ML_CHECK(mask_.empty() || mask_.size() == rows, "TopOneMoE: mask size != rows");
    // router (logits read on the host: 2 numbers per token)
    const Tensor             logits = (*router_)((*norm_r_)(x, ctx), ctx);
    const std::vector<float> l      = logits.to_vector();
    p_.assign(rows * 2, 0.0F);
    lse_.assign(rows, 0.0F);
    choice_.assign(rows, 0);
    std::vector<float> g0(rows, 0.0F), g1(rows, 0.0F);
    std::vector<float> lb = load_bias_->value.to_vector();  // selection only
    const float        explore =
        ctx.training && o_.explore_steps > 0
                   ? o_.explore
                  * std::max(
                      0.0F,
                      1.0F - (static_cast<float>(steps_) / static_cast<float>(o_.explore_steps))
                  )
                   : 0.0F;
    double counted = 0, to_block = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        const float a = l[2 * r], b = l[(2 * r) + 1], mx = std::max(a, b);
        const float ea = std::exp(a - mx), eb = std::exp(b - mx), z = ea + eb;
        p_[2 * r]       = ea / z;
        p_[(2 * r) + 1] = eb / z;
        lse_[r]         = mx + std::log(z);
        int e           = b + lb[1] > a + lb[0] ? 1 : 0;
        if (ctx.training) {
            if (explore > 0 && rng_.uniform() < explore) {
                e = static_cast<int>(rng_.below(2));
            } else if (o_.noise > 0) {
                const double na = a + lb[0] + (o_.noise * rng_.normal());
                const double nb = b + lb[1] + (o_.noise * rng_.normal());
                e               = nb > na ? 1 : 0;
            }
        }
        choice_[r]            = e;
        (e == 0 ? g0 : g1)[r] = p_[(2 * r) + static_cast<std::size_t>(e)];
        const double w        = mask_.empty() ? 1.0 : mask_[r];
        counted += w;
        to_block += w * e;
    }
    stats_.share = counted > 0 ? static_cast<float>(to_block / counted) : 0.0F;
    if (ctx.training && o_.bias_rate > 0 && counted > 0) {  // aux-loss-free balancing
        const float under = stats_.share < o_.target   ? 1.0F
                            : stats_.share > o_.target ? -1.0F
                                                       : 0.0F;
        lb[1] += o_.bias_rate * under;
        lb[0] -= o_.bias_rate * under;
        ops::copy(Tensor::from(lb, {2}).to(x.device()), load_bias_->value);
    }
    stats_.bias      = lb[1] - lb[0];
    const Device dev = x.device();
    Tensor       tg0 = Tensor::from(g0, {s.outer()}).to(dev);
    Tensor       tg1 = Tensor::from(g1, {s.outer()}).to(dev);
    // experts
    const Tensor f  = (*ffn_)((*norm_f_)(x, ctx), ctx);
    const Tensor bo = (*block_)(x, ctx);
    ops::copy(x, y);
    ops::scale_rows(f, tg0, y, true);   // + g0 f
    ops::scale_rows(bo, tg1, y, true);  // + g1 block(x)
    std::vector<float> neg(g1);
    for (float& v : neg) {
        v = -v;
    }
    ops::scale_rows(x, Tensor::from(neg, {s.outer()}).to(dev), y, true);  // - g1 x
    if (ctx.training) {
        ++steps_;
        x_  = x;
        f_  = f;
        bo_ = bo;
        g0_ = tg0;
        g1_ = tg1;
    }
}

void TopOneMoE::backward(const Tensor& dy, Tensor& dx, Context& ctx) {
    ML_PROF_SCOPE(path().c_str(), "backward");
    ML_CHECK(f_.defined(), "TopOneMoE::backward without a training forward");
    const Shape&      s    = x_.shape();
    const std::size_t rows = static_cast<std::size_t>(s.outer());
    const Device      dev  = x_.device();
    // gradient to the chosen gate p_e: <dy, expert_e>
    Tensor dfo = ctx.ws->take({s.outer()}), dbo = ctx.ws->take({s.outer()});
    Tensor dxo = ctx.ws->take({s.outer()});
    ops::row_dots(dy, f_, dfo);
    ops::row_dots(dy, bo_, dbo);
    ops::row_dots(dy, x_, dxo);
    const std::vector<float> df = dfo.to_vector(), db = dbo.to_vector(), dxx = dxo.to_vector();
    // router logits gradient: main path + balance + z-loss
    double counted = 0;
    double frac[2] = {0, 0}, mean_p[2] = {0, 0};
    for (std::size_t r = 0; r < rows; ++r) {
        const double w = mask_.empty() ? 1.0 : mask_[r];
        counted += w;
        frac[choice_[r]] += w;
        mean_p[0] += w * p_[2 * r];
        mean_p[1] += w * p_[(2 * r) + 1];
    }
    const double inv  = counted > 0 ? 1.0 / counted : 0.0;
    const double t[2] = {1.0 - o_.target, o_.target};
    stats_.balance    = static_cast<float>(
        o_.balance
        * ((frac[0] * inv * mean_p[0] * inv / t[0]) + (frac[1] * inv * mean_p[1] * inv / t[1]))
    );
    double             zsum = 0;
    std::vector<float> dl(rows * 2, 0.0F);
    for (std::size_t r = 0; r < rows; ++r) {
        const double w  = mask_.empty() ? 1.0 : mask_[r];
        const double p0 = p_[2 * r], p1 = p_[(2 * r) + 1];
        // dL/dp_i
        double dp[2] = {0, 0};
        dp[choice_[r]] += choice_[r] == 0 ? df[r] : static_cast<double>(db[r]) - dxx[r];
        dp[0] += w * o_.balance * frac[0] * inv * inv / t[0];
        dp[1] += w * o_.balance * frac[1] * inv * inv / t[1];
        const double dot = (p0 * dp[0]) + (p1 * dp[1]);
        double       d0  = p0 * (dp[0] - dot);
        double       d1  = p1 * (dp[1] - dot);
        // z-loss: w_z * mean(lse^2), d/dlogit_j = 2 w_z lse p_j / N
        if (o_.zloss > 0) {
            const double lse = lse_[r];
            zsum += w * lse * lse;
            d0 += w * 2.0 * o_.zloss * lse * p0 * inv;
            d1 += w * 2.0 * o_.zloss * lse * p1 * inv;
        }
        dl[2 * r]       = static_cast<float>(d0);
        dl[(2 * r) + 1] = static_cast<float>(d1);
    }
    stats_.zloss   = static_cast<float>(o_.zloss * zsum * inv);
    Tensor dlogits = Tensor::from(dl, s.with_last(2)).to(dev);
    // router branch
    Tensor dn  = ctx.ws->take(s);
    Tensor tmp = ctx.ws->take(s);
    router_->backward(dlogits, dn, ctx);
    norm_r_->backward(dn, tmp, ctx);
    ops::copy(dy, dx);
    ops::axpy(tmp, dx);
    // FFN expert: d f = g0 dy
    Tensor dfe = ctx.ws->take(s);
    ops::scale_rows(dy, g0_, dfe, false);
    Tensor dn2 = ctx.ws->take(s);
    ffn_->backward(dfe, dn2, ctx);
    norm_f_->backward(dn2, tmp, ctx);
    ops::axpy(tmp, dx);
    // block expert: d block(x) = g1 dy, and the -g1 x term
    Tensor dbe = ctx.ws->take(s);
    ops::scale_rows(dy, g1_, dbe, false);
    block_->backward(dbe, tmp, ctx);
    ops::axpy(tmp, dx);
    std::vector<float> neg = g1_.to_vector();
    for (float& v : neg) {
        v = -v;
    }
    ops::scale_rows(dy, Tensor::from(neg, {s.outer()}).to(dev), dx, true);
}

}  // namespace ml
