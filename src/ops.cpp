// Tensor-level ops: shape checks + device dispatch + profiler records. The iGPU backend adds a
// case per op. FLOP / byte counts are the minimum work: every input read once, every output
// written once (read too when accumulated); transcendentals count kTranscendentalFlops.

#include "ml/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "igpu/backend.hpp"
#include "ml/kernels/cpu.hpp"
#include "ml/profile.hpp"

#ifdef ML_HAVE_IGPU
#include "igpu/ops_igpu.hpp"
#define ML_IGPU(t, call)      \
    if (on_igpu(t)) {         \
        ::ml::prof::on_gpu(); \
        call;                 \
        return;               \
    }
#define ML_IGPU_RET(t, call)  \
    if (on_igpu(t)) {         \
        ::ml::prof::on_gpu(); \
        return call;          \
    }
#else
#define ML_IGPU(t, call)
#define ML_IGPU_RET(t, call)
#endif

namespace ml::ops {

namespace {

constexpr double kF = 4.0;                             // bytes per float
constexpr double kX = ml::prof::kTranscendentalFlops;  // FLOPs per exp / sin / sqrt ...

int as_int(std::int64_t v) {
    ML_CHECK(v <= 0x7fffffff, "dimension too large for an int kernel");
    return static_cast<int>(v);
}

double dbl(std::int64_t v) {
    return static_cast<double>(v);
}

// A tensor on the CPU, or on the iGPU when the backend is built.
void supported(const Tensor& t, const char* op) {
    ML_CHECK(
        t.device().kind == DeviceKind::Cpu || igpu::built(),
        std::string(op) + ": no kernel for " + device_name(t.device()) + " (iGPU backend not built)"
    );
}

bool on_igpu(const Tensor& t) {
    return t.device().kind == DeviceKind::IGpu;
}

void same_numel(const Tensor& a, const Tensor& b, const char* op) {
    ML_CHECK(
        a.numel() == b.numel(),
        std::string(op) + ": size mismatch " + a.shape().str() + " vs " + b.shape().str()
    );
}

void same_shape(const Tensor& a, const Tensor& b, const char* op) {
    ML_CHECK(
        a.shape() == b.shape(),
        std::string(op) + ": shape mismatch " + a.shape().str() + " vs " + b.shape().str()
    );
}

// [B, T, H * dh] from q and the head count implied by tau.
struct Seq {
    int B, T, H, dh;
};
Seq seq_dims(const Tensor& q, const Tensor& tau, const char* op) {
    ML_CHECK(
        q.shape().rank() == 3, std::string(op) + ": expected [B, T, d], got " + q.shape().str()
    );
    const int H = as_int(tau.numel());
    const int d = as_int(q.shape()[2]);
    ML_CHECK(H > 0 && d % H == 0, std::string(op) + ": d not divisible by heads");
    return {as_int(q.shape()[0]), as_int(q.shape()[1]), H, d / H};
}

}  // namespace

void gemm(const Tensor& a, const Tensor& b, Tensor& c, bool ta, bool tb, bool acc) {
    supported(c, "gemm");
    const Shape&       sa = a.shape();
    const Shape&       sb = b.shape();
    const std::int64_t m  = ta ? sa.inner() : sa.outer();
    const std::int64_t k  = ta ? sa.outer() : sa.inner();
    const std::int64_t kb = tb ? sb.inner() : sb.outer();
    const std::int64_t n  = tb ? sb.outer() : sb.inner();
    ML_CHECK(
        k == kb && c.shape().outer() == m && c.shape().inner() == n,
        "gemm: " + sa.str() + (ta ? "^T" : "") + " x " + sb.str() + (tb ? "^T" : "") + " -> "
            + c.shape().str()
    );
    // One record per variant: transposes and accumulation take different GPU paths.
    static constexpr const char* kNames[8] = {
        "gemm", "gemm_tn", "gemm_nt", "gemm_tt", "gemm+=", "gemm_tn+=", "gemm_nt+=", "gemm_tt+="
    };
    ML_PROF_KERNEL(
        kNames[(ta ? 1 : 0) + (tb ? 2 : 0) + (acc ? 4 : 0)],
        2.0 * dbl(m) * dbl(n) * dbl(k),
        kF * (dbl(m) * dbl(k) + dbl(k) * dbl(n) + dbl(m) * dbl(n) * (acc ? 2 : 1))
    );
    ML_IGPU(c, igpu::gemm(a, b, c, as_int(m), as_int(n), as_int(k), ta, tb, acc));
    cpu::gemm(a.f32(), b.f32(), c.f32(), as_int(m), as_int(n), as_int(k), ta, tb, acc);
}

void add_row_vector(Tensor& y, const Tensor& v) {
    supported(y, "add_row_vector");
    ML_CHECK(v.numel() == y.shape().inner(), "add_row_vector: vector size != columns");
    ML_PROF_KERNEL("add_row_vector", dbl(y.numel()), kF * (2.0 * dbl(y.numel()) + dbl(v.numel())));
    ML_IGPU(y, igpu::add_row_vector(y, v));
    cpu::add_row_vector(y.f32(), v.f32(), as_int(y.shape().outer()), as_int(y.shape().inner()));
}

void col_sums(const Tensor& x, Tensor& out) {
    supported(x, "col_sums");
    ML_CHECK(out.numel() == x.shape().inner(), "col_sums: output size != columns");
    ML_PROF_KERNEL("col_sums", dbl(x.numel()), kF * (dbl(x.numel()) + 2.0 * dbl(out.numel())));
    ML_IGPU(x, igpu::col_sums(x, out));
    cpu::col_sums(x.f32(), out.f32(), as_int(x.shape().outer()), as_int(x.shape().inner()));
}

void mul_row_vector(Tensor& y, const Tensor& v) {
    supported(y, "mul_row_vector");
    ML_CHECK(v.numel() == y.shape().inner(), "mul_row_vector: vector size != columns");
    ML_PROF_KERNEL("mul_row_vector", dbl(y.numel()), kF * (2.0 * dbl(y.numel()) + dbl(v.numel())));
    ML_IGPU(y, igpu::mul_row_vector(y, v));
    cpu::mul_row_vector(y.f32(), v.f32(), as_int(y.shape().outer()), as_int(y.shape().inner()));
}

void col_dots(const Tensor& a, const Tensor& b, Tensor& out) {
    supported(a, "col_dots");
    same_shape(a, b, "col_dots");
    ML_CHECK(out.numel() == a.shape().inner(), "col_dots: output size != columns");
    ML_PROF_KERNEL(
        "col_dots", 2.0 * dbl(a.numel()), kF * (2.0 * dbl(a.numel()) + 2.0 * dbl(out.numel()))
    );
    ML_IGPU(a, igpu::col_dots(a, b, out));
    cpu::col_dots(
        a.f32(), b.f32(), out.f32(), as_int(a.shape().outer()), as_int(a.shape().inner())
    );
}

void normalize_rows_fwd(const Tensor& x, Tensor& y, Tensor& inv) {
    supported(x, "normalize_rows_fwd");
    same_shape(x, y, "normalize_rows_fwd");
    const std::int64_t m = x.shape().outer();
    ML_CHECK(inv.numel() == m, "normalize_rows_fwd: inv size");
    ML_PROF_KERNEL(
        "normalize_rows_fwd", dbl(x.numel()) * 3 + dbl(m) * kX, kF * (2.0 * dbl(x.numel()) + dbl(m))
    );
    ML_IGPU(x, igpu::normalize_rows_fwd(x, y, inv));
    cpu::normalize_rows_fwd(x.f32(), y.f32(), inv.f32(), as_int(m), as_int(x.shape().inner()));
}

void normalize_rows_bwd(const Tensor& y, const Tensor& inv, const Tensor& dy, Tensor& dx) {
    supported(y, "normalize_rows_bwd");
    same_shape(y, dy, "normalize_rows_bwd");
    same_shape(y, dx, "normalize_rows_bwd");
    const std::int64_t m = y.shape().outer();
    ML_PROF_KERNEL("normalize_rows_bwd", dbl(y.numel()) * 5, kF * (3.0 * dbl(y.numel()) + dbl(m)));
    ML_IGPU(y, igpu::normalize_rows_bwd(y, inv, dy, dx));
    cpu::normalize_rows_bwd(
        y.f32(), inv.f32(), dy.f32(), dx.f32(), as_int(m), as_int(y.shape().inner())
    );
}

void sigmoid_fwd(const Tensor& x, Tensor& y) {
    supported(x, "sigmoid_fwd");
    same_numel(x, y, "sigmoid_fwd");
    ML_PROF_KERNEL("sigmoid_fwd", (2 * kX) * dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::sigmoid_fwd(x, y));
    cpu::sigmoid_fwd(x.f32(), y.f32(), x.numel());
}

void sigmoid_bwd(const Tensor& y, const Tensor& dy, Tensor& dx) {
    supported(y, "sigmoid_bwd");
    same_numel(y, dy, "sigmoid_bwd");
    same_numel(y, dx, "sigmoid_bwd");
    ML_PROF_KERNEL("sigmoid_bwd", 3.0 * dbl(y.numel()), kF * 3.0 * dbl(y.numel()));
    ML_IGPU(y, igpu::sigmoid_bwd(y, dy, dx));
    cpu::sigmoid_bwd(y.f32(), dy.f32(), dx.f32(), y.numel());
}

void softplus_fwd(const Tensor& u, Tensor& y) {
    supported(u, "softplus_fwd");
    same_numel(u, y, "softplus_fwd");
    ML_PROF_KERNEL("softplus_fwd", (2 * kX) * dbl(u.numel()), kF * 2.0 * dbl(u.numel()));
    ML_IGPU(u, igpu::softplus_fwd(u, y));
    cpu::softplus_fwd(u.f32(), y.f32(), u.numel());
}

void temperature_fwd(const Tensor& c, const Tensor& g, const Tensor& b, Tensor& u, Tensor& t) {
    supported(c, "temperature_fwd");
    const int m = as_int(c.shape().outer()), groups = as_int(c.shape().inner());
    ML_CHECK(
        g.numel() == groups && b.numel() == groups,
        "temperature_fwd: g, b must have groups elements"
    );
    same_numel(c, u, "temperature_fwd");
    same_numel(c, t, "temperature_fwd");
    const double n = dbl(c.numel());
    ML_PROF_KERNEL("temperature_fwd", (3.0 + 4 * kX) * n, kF * 3.0 * n);
    ML_IGPU(c, igpu::temperature_fwd(c, g, b, u, t, m, groups));
    cpu::temperature_fwd(c.f32(), g.f32(), b.f32(), u.f32(), t.f32(), m, groups);
}

void temperature_bwd(
    const Tensor& c,
    const Tensor& u,
    const Tensor& g,
    const Tensor& b,
    const Tensor& dt,
    Tensor&       dc,
    Tensor&       dg,
    Tensor&       db
) {
    supported(c, "temperature_bwd");
    const int m = as_int(c.shape().outer()), groups = as_int(c.shape().inner());
    ML_CHECK(
        g.numel() == groups && b.numel() == groups,
        "temperature_bwd: g, b must have groups elements"
    );
    same_numel(c, dt, "temperature_bwd");
    same_numel(c, dc, "temperature_bwd");
    const double n = dbl(c.numel());
    ML_PROF_KERNEL("temperature_bwd", (5.0 + kX) * n, kF * 4.0 * n);
    ML_IGPU(c, igpu::temperature_bwd(c, u, g, b, dt, dc, dg, db, m, groups));
    cpu::temperature_bwd(
        c.f32(), u.f32(), g.f32(), b.f32(), dt.f32(), dc.f32(), dg.f32(), db.f32(), m, groups
    );
}

void softplus_bwd(const Tensor& u, const Tensor& dy, Tensor& du) {
    supported(u, "softplus_bwd");
    same_numel(u, dy, "softplus_bwd");
    same_numel(u, du, "softplus_bwd");
    ML_PROF_KERNEL("softplus_bwd", (2 * kX + 2) * dbl(u.numel()), kF * 3.0 * dbl(u.numel()));
    ML_IGPU(u, igpu::softplus_bwd(u, dy, du));
    cpu::softplus_bwd(u.f32(), dy.f32(), du.f32(), u.numel());
}

void sincos_fwd(
    const Tensor& z,
    const Tensor& t,
    const Tensor& kappa,
    Tensor&       y,
    int           groups,
    bool          rope,
    float         rope_theta
) {
    supported(z, "sincos_fwd");
    same_shape(z, y, "sincos_fwd");
    const std::int64_t m     = z.shape().outer();
    const std::int64_t width = z.shape().inner();
    ML_CHECK(
        groups > 0 && width % (2 * groups) == 0,
        "sincos_fwd: width " + std::to_string(width) + " not divisible into "
            + std::to_string(groups) + " groups of pairs"
    );
    ML_CHECK(t.numel() == m * groups && kappa.numel() == groups, "sincos_fwd: t / kappa size");
    int seq = 0;
    if (rope) {
        ML_CHECK(z.shape().rank() == 3, "sincos_fwd: rope needs [B, T, d], got " + z.shape().str());
        seq = as_int(z.shape()[1]);
    }
    const double n = dbl(z.numel());
    // per pair: exp, sqrt, sin, cos (+ a pow per pair index), ~8 plain ops
    ML_PROF_KERNEL("sincos_fwd", n / 2 * (4 * kX + 8), kF * (2.0 * n + dbl(t.numel())));
    ML_IGPU(
        z, igpu::sincos_fwd(z, t, kappa, y, groups, as_int(width / (2 * groups)), seq, rope_theta)
    );
    cpu::sincos_fwd(
        z.f32(),
        t.f32(),
        kappa.f32(),
        y.f32(),
        as_int(m),
        groups,
        as_int(width / (2 * groups)),
        seq,
        rope_theta
    );
}

void sincos_bwd(
    const Tensor& z,
    const Tensor& t,
    const Tensor& kappa,
    const Tensor& y,
    const Tensor& dy,
    Tensor&       dz,
    Tensor&       dt,
    Tensor&       dkappa,
    int           groups
) {
    supported(z, "sincos_bwd");
    same_shape(z, y, "sincos_bwd");
    same_shape(z, dy, "sincos_bwd");
    same_shape(z, dz, "sincos_bwd");
    same_numel(t, dt, "sincos_bwd");
    const std::int64_t m     = z.shape().outer();
    const std::int64_t width = z.shape().inner();
    const double       n     = dbl(z.numel());
    ML_PROF_KERNEL("sincos_bwd", n / 2 * 20, kF * (4.0 * n + 2.0 * dbl(t.numel())));
    ML_IGPU(
        z,
        igpu::sincos_bwd(z, t, kappa, y, dy, dz, dt, dkappa, groups, as_int(width / (2 * groups)))
    );
    cpu::sincos_bwd(
        z.f32(),
        t.f32(),
        kappa.f32(),
        y.f32(),
        dy.f32(),
        dz.f32(),
        dt.f32(),
        dkappa.f32(),
        as_int(m),
        groups,
        as_int(width / (2 * groups))
    );
}

void stream_update_fwd(
    const Tensor& h, const Tensor& y, const Tensor& alpha, Tensor& out, Tensor& inv
) {
    supported(h, "stream_update_fwd");
    same_shape(h, y, "stream_update_fwd");
    same_shape(h, out, "stream_update_fwd");
    const std::int64_t m = h.shape().outer();
    const std::int64_t d = h.shape().inner();
    ML_CHECK(alpha.numel() == d && inv.numel() == m, "stream_update_fwd: alpha / inv size");
    const double n = dbl(h.numel());
    ML_PROF_KERNEL("stream_update_fwd", n * (6 + kX), kF * (3.0 * n + dbl(m)));
    ML_IGPU(h, igpu::stream_update_fwd(h, y, alpha, out, inv));
    cpu::stream_update_fwd(
        h.f32(), y.f32(), alpha.f32(), out.f32(), inv.f32(), as_int(m), as_int(d)
    );
}

void stream_update_bwd(
    const Tensor& h,
    const Tensor& y,
    const Tensor& alpha,
    const Tensor& out,
    const Tensor& inv,
    const Tensor& dout,
    Tensor&       dh,
    Tensor&       dy,
    Tensor&       dalpha
) {
    supported(h, "stream_update_bwd");
    same_shape(h, dout, "stream_update_bwd");
    same_shape(h, dh, "stream_update_bwd");
    same_shape(h, dy, "stream_update_bwd");
    const std::int64_t m = h.shape().outer();
    const std::int64_t d = h.shape().inner();
    const double       n = dbl(h.numel());
    ML_PROF_KERNEL("stream_update_bwd", n * (12 + kX), kF * 6.0 * n);
    ML_IGPU(h, igpu::stream_update_bwd(h, y, alpha, out, inv, dout, dh, dy, dalpha));
    cpu::stream_update_bwd(
        h.f32(),
        y.f32(),
        alpha.f32(),
        out.f32(),
        inv.f32(),
        dout.f32(),
        dh.f32(),
        dy.f32(),
        dalpha.f32(),
        as_int(m),
        as_int(d)
    );
}

Shape attention_probs_shape(const Shape& q, std::int64_t heads, int window) {
    ML_CHECK(q.rank() == 3, "attention_probs_shape: expected [B, T, H dh], got " + q.str());
    if (window > 0) {
        return {q[0], heads, q[1], window};
    }
    const std::int64_t side = (q[1] + 31) / 32 * 32;
    return {q[0], heads, side, side};
}

void attention_fwd(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& tau,
    Tensor&       o,
    Tensor&       probs,
    int           window
) {
    supported(q, "attention_fwd");
    same_shape(q, k, "attention_fwd");
    same_shape(q, v, "attention_fwd");
    same_shape(q, o, "attention_fwd");
    const Seq s = seq_dims(q, tau, "attention_fwd");
    ML_CHECK(window >= 0, "attention_fwd: window must be >= 0");
    ML_CHECK(
        probs.numel() == attention_probs_shape(q.shape(), s.H, window).numel(),
        "attention_fwd: probs must have the shape of attention_probs_shape, got "
            + probs.shape().str()
    );
    // pairs per (b, h): T (T + 1) / 2 causal, about T W banded; per pair: qk dot, exp, pv axpy
    const double pairs = window > 0 ? dbl(s.B) * s.H * s.T * std::min(window, s.T)
                                    : dbl(s.B) * s.H * s.T * (s.T + 1) / 2.0;
    ML_PROF_KERNEL(
        "attention_fwd", pairs * (4.0 * s.dh + kX + 3), kF * (4.0 * dbl(q.numel()) + pairs)
    );
    ML_IGPU(q, igpu::attention_fwd(q, k, v, tau, o, probs, s.B, s.T, s.H, s.dh, window));
    if (window > 0) {
        cpu::attention_band_fwd(
            q.f32(), k.f32(), v.f32(), tau.f32(), o.f32(), probs.f32(), s.B, s.T, s.H, s.dh, window
        );
        return;
    }
    cpu::attention_fwd(
        q.f32(), k.f32(), v.f32(), tau.f32(), o.f32(), probs.f32(), s.B, s.T, s.H, s.dh, 0
    );
}

void attention_bwd(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& tau,
    const Tensor& probs,
    const Tensor& d_o,
    Tensor&       dq,
    Tensor&       dk,
    Tensor&       dv,
    Tensor&       dtau,
    int           window
) {
    supported(q, "attention_bwd");
    same_shape(q, d_o, "attention_bwd");
    same_shape(q, dq, "attention_bwd");
    same_shape(q, dk, "attention_bwd");
    same_shape(q, dv, "attention_bwd");
    const Seq    s     = seq_dims(q, tau, "attention_bwd");
    const double pairs = window > 0 ? dbl(s.B) * s.H * s.T * std::min(window, s.T)
                                    : dbl(s.B) * s.H * s.T * (s.T + 1) / 2.0;
    ML_PROF_KERNEL("attention_bwd", pairs * (10.0 * s.dh + 6), kF * (7.0 * dbl(q.numel()) + pairs));
    ML_IGPU(
        q,
        igpu::attention_bwd(q, k, v, tau, probs, d_o, dq, dk, dv, dtau, s.B, s.T, s.H, s.dh, window)
    );
    if (window > 0) {
        cpu::attention_band_bwd(
            q.f32(),
            k.f32(),
            v.f32(),
            tau.f32(),
            probs.f32(),
            d_o.f32(),
            dq.f32(),
            dk.f32(),
            dv.f32(),
            dtau.f32(),
            s.B,
            s.T,
            s.H,
            s.dh,
            window
        );
        return;
    }
    cpu::attention_bwd(
        q.f32(),
        k.f32(),
        v.f32(),
        tau.f32(),
        probs.f32(),
        d_o.f32(),
        dq.f32(),
        dk.f32(),
        dv.f32(),
        dtau.f32(),
        s.B,
        s.T,
        s.H,
        s.dh,
        window
    );
}

namespace {
struct LruDims {
    int B, T, d;
};
LruDims lru_dims(
    const Tensor& x, const Tensor& nu, const Tensor& h0, const char* op, std::int64_t state = 1
) {
    ML_CHECK(
        x.shape().rank() == 3, std::string(op) + ": expected x [B, T, d], got " + x.shape().str()
    );
    const LruDims s{as_int(x.shape()[0]), as_int(x.shape()[1]), as_int(x.shape()[2])};
    ML_CHECK(nu.numel() == s.d, std::string(op) + ": nu must be [d]");
    ML_CHECK(
        h0.numel() == state * s.B * s.d,
        std::string(op) + (state == 1 ? ": h0 must be [B, d]" : ": h0 must be [B, 2w]")
    );
    return s;
}
}  // namespace

void mul(const Tensor& a, const Tensor& b, Tensor& y) {
    supported(a, "mul");
    same_numel(a, b, "mul");
    same_numel(a, y, "mul");
    ML_PROF_KERNEL("mul", dbl(a.numel()), kF * 3.0 * dbl(a.numel()));
    ML_IGPU(a, igpu::mul(a, b, y));
    cpu::mul(a.f32(), b.f32(), y.f32(), a.numel());
}

void crglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    float         c
) {
    supported(v, "crglru_fwd");
    same_shape(v, h, "crglru_fwd");
    const LruDims s = lru_dims(r, nu, h0, "crglru_fwd", 2);
    ML_CHECK(
        v.shape().rank() == 3 && v.shape()[0] == s.B && v.shape()[1] == s.T
            && v.shape()[2] == 2 * std::int64_t{s.d},
        "crglru_fwd: v must be [B, T, 2w] for r [B, T, w]"
    );
    ML_CHECK(theta.numel() == s.d, "crglru_fwd: theta must be [w]");
    ML_CHECK(last.numel() == std::int64_t{2} * s.B * s.d, "crglru_fwd: last must be [B, 2w]");
    ML_PROF_KERNEL("crglru_fwd", (12.0 + 4 * kX) * dbl(r.numel()), kF * 5.0 * dbl(r.numel()));
    ML_IGPU(v, igpu::crglru_fwd(v, r, nu, theta, h0, h, last, s.B, s.T, s.d, c));
    cpu::crglru_fwd(
        v.f32(), r.f32(), nu.f32(), theta.f32(), h0.f32(), h.f32(), last.f32(), s.B, s.T, s.d, c
    );
}

void crglru_bwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dv,
    Tensor&       dr,
    Tensor&       dnu,
    Tensor&       dtheta,
    float         c
) {
    supported(v, "crglru_bwd");
    same_shape(v, h, "crglru_bwd");
    same_shape(v, dh, "crglru_bwd");
    same_shape(v, dv, "crglru_bwd");
    same_shape(r, dr, "crglru_bwd");
    const LruDims s = lru_dims(r, nu, h0, "crglru_bwd", 2);
    ML_CHECK(v.numel() == 2 * r.numel(), "crglru_bwd: v must be [B, T, 2w]");
    ML_CHECK(theta.numel() == s.d && dtheta.numel() == s.d, "crglru_bwd: theta must be [w]");
    ML_PROF_KERNEL("crglru_bwd", (40.0 + 4 * kX) * dbl(r.numel()), kF * 11.0 * dbl(r.numel()));
    ML_IGPU(v, igpu::crglru_bwd(v, r, nu, theta, h0, h, dh, dv, dr, dnu, dtheta, s.B, s.T, s.d, c));
    cpu::crglru_bwd(
        v.f32(),
        r.f32(),
        nu.f32(),
        theta.f32(),
        h0.f32(),
        h.f32(),
        dh.f32(),
        dv.f32(),
        dr.f32(),
        dnu.f32(),
        dtheta.f32(),
        s.B,
        s.T,
        s.d,
        c
    );
}

void rmsnorm_fwd(const Tensor& x, const Tensor& w, Tensor& y, Tensor& inv, float eps) {
    supported(x, "rmsnorm_fwd");
    same_shape(x, y, "rmsnorm_fwd");
    const std::int64_t m = x.shape().outer(), n = x.shape().inner();
    ML_CHECK(w.numel() == n, "rmsnorm_fwd: w must be [n]");
    ML_CHECK(inv.numel() == m, "rmsnorm_fwd: inv size");
    ML_PROF_KERNEL("rmsnorm_fwd", dbl(x.numel()) * 4 + dbl(m) * kX, kF * (2.0 * dbl(x.numel())));
    ML_IGPU(x, igpu::rmsnorm_fwd(x, w, y, inv, eps));
    cpu::rmsnorm_fwd(x.f32(), w.f32(), y.f32(), inv.f32(), as_int(m), as_int(n), eps);
}

void rmsnorm_bwd(
    const Tensor& x, const Tensor& w, const Tensor& inv, const Tensor& dy, Tensor& dx, Tensor& dw
) {
    supported(x, "rmsnorm_bwd");
    same_shape(x, dy, "rmsnorm_bwd");
    same_shape(x, dx, "rmsnorm_bwd");
    const std::int64_t m = x.shape().outer(), n = x.shape().inner();
    ML_CHECK(w.numel() == n && dw.numel() == n, "rmsnorm_bwd: w, dw must be [n]");
    ML_CHECK(inv.numel() == m, "rmsnorm_bwd: inv size");
    ML_PROF_KERNEL("rmsnorm_bwd", dbl(x.numel()) * 9, kF * (4.0 * dbl(x.numel())));
    ML_IGPU(x, igpu::rmsnorm_bwd(x, w, inv, dy, dx, dw));
    cpu::rmsnorm_bwd(
        x.f32(), w.f32(), inv.f32(), dy.f32(), dx.f32(), dw.f32(), as_int(m), as_int(n)
    );
}

void muon_momentum(const Tensor& g, Tensor& m, Tensor& u, Tensor& part, bool trans, float beta) {
    supported(g, "muon_momentum");
    ML_CHECK(g.shape().rank() == 2, "muon_momentum: g must be a matrix");
    same_numel(g, m, "muon_momentum");
    same_numel(g, u, "muon_momentum");
    ML_CHECK(part.numel() == (g.numel() + 255) / 256, "muon_momentum: part size");
    ML_PROF_KERNEL("muon_momentum", 6.0 * dbl(g.numel()), kF * 5.0 * dbl(g.numel()));
    const int rows = as_int(g.shape()[0]), cols = as_int(g.shape()[1]);
    ML_IGPU(g, igpu::muon_momentum(g, m, u, part, rows, cols, trans, beta));
    cpu::muon_momentum(g.f32(), m.f32(), u.f32(), part.f32(), rows, cols, trans, beta);
}

void muon_normalize(Tensor& x, const Tensor& part, float eps) {
    supported(x, "muon_normalize");
    ML_PROF_KERNEL("muon_normalize", dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::muon_normalize(x, part, eps));
    cpu::muon_normalize(x.f32(), part.f32(), part.numel(), x.numel(), eps);
}

void lincomb(const Tensor& x, const Tensor& y, Tensor& out, float a, float b) {
    supported(x, "lincomb");
    same_numel(x, y, "lincomb");
    same_numel(x, out, "lincomb");
    ML_PROF_KERNEL("lincomb", 3.0 * dbl(x.numel()), kF * 3.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::lincomb(x, y, out, a, b));
    cpu::lincomb(x.f32(), y.f32(), out.f32(), x.numel(), a, b);
}

void muon_update(Tensor& w, Tensor& g, const Tensor& o, bool trans, float lr, float keep) {
    supported(w, "muon_update");
    ML_CHECK(w.shape().rank() == 2, "muon_update: w must be a matrix");
    same_numel(w, g, "muon_update");
    same_numel(w, o, "muon_update");
    ML_PROF_KERNEL("muon_update", 3.0 * dbl(w.numel()), kF * 4.0 * dbl(w.numel()));
    const int rows = as_int(w.shape()[0]), cols = as_int(w.shape()[1]);
    ML_IGPU(w, igpu::muon_update(w, g, o, rows, cols, trans, lr, keep));
    cpu::muon_update(w.f32(), g.f32(), o.f32(), rows, cols, trans, lr, keep);
}

void gemm_batched(GemmBatch& gb) {
    ML_CHECK(!gb.items.empty(), "gemm_batched: no items");
    std::vector<cpu::GemmProblem> probs;
    for (const GemmBatch::Item& it : gb.items) {
        const auto& sa = it.a->shape();
        const auto& sb = it.b->shape();
        const auto& sc = it.c->shape();
        ML_CHECK(sa.rank() == 2 && sb.rank() == 2 && sc.rank() == 2, "gemm_batched: matrices only");
        const int m = as_int(it.ta ? sa[1] : sa[0]), k = as_int(it.ta ? sa[0] : sa[1]);
        const int kb = as_int(it.tb ? sb[1] : sb[0]), n = as_int(it.tb ? sb[0] : sb[1]);
        ML_CHECK(k == kb && sc[0] == m && sc[1] == n, "gemm_batched: shapes");
        const int lda = as_int(sa[1]), ldb = as_int(sb[1]);
        probs.push_back(
            {nullptr,
             it.ta ? 1 : lda,
             it.ta ? lda : 1,
             nullptr,
             it.tb ? 1 : ldb,
             it.tb ? ldb : 1,
             nullptr,
             nullptr,
             n,
             m,
             n,
             k,
             it.alpha,
             it.beta}
        );
        gb.max_m = std::max(gb.max_m, m);
        gb.max_n = std::max(gb.max_n, n);
    }
    double flops = 0;
    for (const auto& p : probs) {
        flops += 2.0 * p.m * p.n * p.k;
    }
    ML_PROF_KERNEL("gemm_batched", flops, 0.0);
    ML_IGPU(*gb.items[0].c, igpu::gemm_batched(gb, probs));
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const GemmBatch::Item& it = gb.items[i];
        probs[i].a                = it.a->f32();
        probs[i].b                = it.b->f32();
        probs[i].c                = it.c->f32();
        probs[i].e                = it.e != nullptr ? it.e->f32() : nullptr;
    }
    cpu::gemm_batched(probs.data(), static_cast<int>(probs.size()));
}

void newton_schulz(NewtonSchulz& ns, int steps) {
    ML_CHECK(!ns.items.empty(), "newton_schulz: no items");
    double flops = 0;
    for (const NewtonSchulz::Item& it : ns.items) {
        const Shape& s = it.x.shape();
        ML_CHECK(s.rank() == 2 && s[0] >= s[1], "newton_schulz: expected [m, n], m >= n");
        flops += steps * dbl(s[1]) * dbl(s[1]) * (4.0 * dbl(s[0]) + 2.0 * dbl(s[1]));
    }
    ML_PROF_KERNEL("newton_schulz", flops, 0.0);
    if (!ns.ready) {
        std::vector<NewtonSchulz::Item*> rest;
#ifdef ML_HAVE_IGPU
        if (ns.items[0].x.device().kind == DeviceKind::IGpu) {
            rest = igpu::newton_schulz_groups(ns);
        } else
#endif
        {
            for (NewtonSchulz::Item& it : ns.items) {
                rest.push_back(&it);
            }
        }
        // three products: G = X^T X;  P = c G G + b G;  X' = X P + a X
        for (NewtonSchulz::Item* it : rest) {
            for (int par = 0; par < 2; ++par) {
                Tensor& x    = par == 0 ? it->x : it->next;
                Tensor& next = par == 0 ? it->next : it->x;
                ns.gram[par].items.push_back({&x, true, &x, false, &it->gram, nullptr, 0.0F, 1.0F});
                ns.step[par].items.push_back({&x, false, &it->poly, false, &next, &x, ns.a, 1.0F});
            }
            ns.poly.items.push_back(
                {&it->gram, false, &it->gram, false, &it->poly, &it->gram, ns.b, ns.c}
            );
        }
        ns.ready = true;
    }
#ifdef ML_HAVE_IGPU
    for (const NewtonSchulz::Group& group : ns.groups) {
        igpu::newton_schulz(ns, group, steps);
    }
#endif
    for (int k = 0; k < steps && !ns.poly.items.empty(); ++k) {
        gemm_batched(ns.gram[k % 2]);
        gemm_batched(ns.poly);
        gemm_batched(ns.step[k % 2]);
    }
}

void cglru_fwd(const Tensor& p, const Tensor& h0, Tensor& h, Tensor& last) {
    supported(p, "cglru_fwd");
    ML_CHECK(p.shape().rank() == 3 && p.shape()[2] % 4 == 0, "cglru_fwd: p must be [B, T, 4w]");
    const int B = as_int(p.shape()[0]), T = as_int(p.shape()[1]), w = as_int(p.shape()[2] / 4);
    ML_CHECK(h.numel() == std::int64_t{2} * B * T * w, "cglru_fwd: h must be [B, T, 2w]");
    ML_CHECK(
        h0.numel() == std::int64_t{2} * B * w && last.numel() == h0.numel(),
        "cglru_fwd: h0, last must be [B, 2w]"
    );
    ML_PROF_KERNEL(
        "cglru_fwd", (14.0 + 3 * kX) * dbl(h.numel() / 2), kF * 6.0 * dbl(h.numel() / 2)
    );
    ML_IGPU(p, igpu::cglru_fwd(p, h0, h, last, B, T, w));
    cpu::cglru_fwd(p.f32(), h0.f32(), h.f32(), last.f32(), B, T, w);
}

void cglru_bwd(const Tensor& p, const Tensor& h0, const Tensor& h, const Tensor& dh, Tensor& dp) {
    supported(p, "cglru_bwd");
    same_shape(p, dp, "cglru_bwd");
    same_shape(h, dh, "cglru_bwd");
    const int B = as_int(p.shape()[0]), T = as_int(p.shape()[1]), w = as_int(p.shape()[2] / 4);
    ML_PROF_KERNEL(
        "cglru_bwd", (30.0 + 3 * kX) * dbl(h.numel() / 2), kF * 12.0 * dbl(h.numel() / 2)
    );
    ML_IGPU(p, igpu::cglru_bwd(p, h0, h, dh, dp, B, T, w));
    cpu::cglru_bwd(p.f32(), h0.f32(), h.f32(), dh.f32(), dp.f32(), B, T, w);
}

void concat_cols(const Tensor& a, const Tensor& b, Tensor& y) {
    supported(a, "concat_cols");
    const std::int64_t m = a.shape().outer(), na = a.shape().inner(), nb = b.shape().inner();
    ML_CHECK(
        b.shape().outer() == m && y.shape().outer() == m && y.shape().inner() == na + nb,
        "concat_cols: shapes"
    );
    ML_PROF_KERNEL("concat_cols", 0.0, kF * 2.0 * dbl(y.numel()));
    ML_IGPU(a, igpu::concat_cols(a, b, y));
    cpu::concat_cols(a.f32(), b.f32(), y.f32(), as_int(m), as_int(na), as_int(nb));
}

void split_cols(const Tensor& y, Tensor& a, Tensor& b) {
    supported(y, "split_cols");
    const std::int64_t m = a.shape().outer(), na = a.shape().inner(), nb = b.shape().inner();
    ML_CHECK(
        b.shape().outer() == m && y.shape().outer() == m && y.shape().inner() == na + nb,
        "split_cols: shapes"
    );
    ML_PROF_KERNEL("split_cols", 0.0, kF * 2.0 * dbl(y.numel()));
    ML_IGPU(y, igpu::split_cols(y, a, b));
    cpu::split_cols(y.f32(), a.f32(), b.f32(), as_int(m), as_int(na), as_int(nb));
}

void pair_mul_fwd(const Tensor& x, const Tensor& g, Tensor& y) {
    supported(x, "pair_mul_fwd");
    same_shape(x, y, "pair_mul_fwd");
    const std::int64_t m = x.shape().outer(), w = g.shape().inner();
    ML_CHECK(
        x.shape().inner() == 2 * w && g.shape().outer() == m,
        "pair_mul_fwd: x [..., 2w], g [..., w]"
    );
    ML_PROF_KERNEL("pair_mul_fwd", dbl(x.numel()), kF * 2.5 * dbl(x.numel()));
    ML_IGPU(x, igpu::pair_mul_fwd(x, g, y));
    cpu::pair_mul_fwd(x.f32(), g.f32(), y.f32(), as_int(m), as_int(w));
}

void pair_mul_bwd(const Tensor& x, const Tensor& g, const Tensor& dy, Tensor& dx, Tensor& dg) {
    supported(x, "pair_mul_bwd");
    same_shape(x, dy, "pair_mul_bwd");
    same_shape(x, dx, "pair_mul_bwd");
    same_shape(g, dg, "pair_mul_bwd");
    const std::int64_t m = x.shape().outer(), w = g.shape().inner();
    ML_CHECK(
        x.shape().inner() == 2 * w && g.shape().outer() == m,
        "pair_mul_bwd: x [..., 2w], g [..., w]"
    );
    ML_PROF_KERNEL("pair_mul_bwd", 3.0 * dbl(x.numel()), kF * 4.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::pair_mul_bwd(x, g, dy, dx, dg));
    cpu::pair_mul_bwd(x.f32(), g.f32(), dy.f32(), dx.f32(), dg.f32(), as_int(m), as_int(w));
}

namespace {
void rope_any(
    const Tensor& x, Tensor& y, int heads, float theta, float sign, const char* name, int offset
) {
    supported(x, name);
    same_numel(x, y, name);
    const Shape& s = x.shape();
    ML_CHECK(
        s.rank() == 3 && s[2] % (2 * heads) == 0,
        std::string(name) + ": need [B, T, heads * even dh]"
    );
    const int rows = static_cast<int>(s[0] * s[1]), T = static_cast<int>(s[1]);
    const int dh = static_cast<int>(s[2]) / heads;
    ML_PROF_KERNEL(name, dbl(x.numel()) * 2 * kX, kF * 3.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::rope(x, y, rows, T, heads, dh, theta, sign, offset));
    cpu::rope(x.f32(), y.f32(), rows, T, heads, dh, theta, sign, offset);
}
}  // namespace

void cache_write(const Tensor& x, Tensor& cache, int t) {
    supported(x, "cache_write");
    const Shape& c = cache.shape();
    ML_CHECK(c.rank() == 3 && x.numel() == c[0] * c[2] && t < c[1], "cache_write: bad shapes");
    ML_PROF_KERNEL("cache_write", 2.0 * dbl(x.numel()), 0.0);
    ML_IGPU(x, igpu::cache_write(x, cache, as_int(c[0]), as_int(c[1]), as_int(c[2]), t));
    cpu::cache_write(x.f32(), cache.f32(), as_int(c[0]), as_int(c[1]), as_int(c[2]), t);
}

void attend_one(
    const Tensor& q,
    const Tensor& kc,
    const Tensor& vc,
    const Tensor& scale,
    Tensor&       o,
    int           t,
    int           window
) {
    supported(q, "attend_one");
    const Shape& c = kc.shape();
    const int    H = as_int(scale.numel()), d = as_int(c[2]), B = as_int(c[0]);
    ML_CHECK(
        q.numel() == c[0] * c[2] && o.numel() == q.numel() && d % H == 0, "attend_one: bad shapes"
    );
    const int keys = window > 0 ? std::min(window, t + 1) : t + 1;
    ML_PROF_KERNEL("attend_one", dbl(B) * keys * d * 2.0, kF * dbl(B) * keys * d * 4.0);
    ML_IGPU(q, igpu::attend_one(q, kc, vc, scale, o, B, as_int(c[1]), H, d / H, t, window));
    cpu::attend_one(
        q.f32(), kc.f32(), vc.f32(), scale.f32(), o.f32(), B, as_int(c[1]), H, d / H, t, window
    );
}

void scale_rows(const Tensor& x, const Tensor& g, Tensor& y, bool accumulate) {
    supported(x, "scale_rows");
    same_numel(x, y, "scale_rows");
    ML_CHECK(g.numel() == x.shape().outer(), "scale_rows: one gate per row");
    ML_PROF_KERNEL("scale_rows", dbl(x.numel()), kF * (accumulate ? 3.0 : 2.0) * dbl(x.numel()));
    ML_IGPU(x, igpu::scale_rows(x, g, y, accumulate));
    cpu::scale_rows(
        x.f32(), g.f32(), y.f32(), as_int(x.shape().outer()), as_int(x.shape().inner()), accumulate
    );
}

void row_dots(const Tensor& a, const Tensor& b, Tensor& out) {
    supported(a, "row_dots");
    same_shape(a, b, "row_dots");
    ML_CHECK(out.numel() == a.shape().outer(), "row_dots: one output per row");
    ML_PROF_KERNEL("row_dots", 2.0 * dbl(a.numel()), kF * 2.0 * dbl(a.numel()));
    ML_IGPU(a, igpu::row_dots(a, b, out));
    cpu::row_dots(
        a.f32(), b.f32(), out.f32(), as_int(a.shape().outer()), as_int(a.shape().inner())
    );
}

void rope_fwd(const Tensor& x, Tensor& y, int heads, float theta, int offset) {
    rope_any(x, y, heads, theta, 1.0F, "rope_fwd", offset);
}

void rope_bwd(const Tensor& dy, Tensor& dx, int heads, float theta) {
    rope_any(dy, dx, heads, theta, -1.0F, "rope_bwd", 0);
}

void gelu_fwd(const Tensor& x, Tensor& y) {
    supported(x, "gelu_fwd");
    same_numel(x, y, "gelu_fwd");
    ML_PROF_KERNEL("gelu_fwd", dbl(x.numel()) * (3 + kX), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::gelu_fwd(x, y));
    cpu::gelu_fwd(x.f32(), y.f32(), x.numel());
}

void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx) {
    supported(x, "gelu_bwd");
    same_numel(x, dy, "gelu_bwd");
    same_numel(x, dx, "gelu_bwd");
    ML_PROF_KERNEL("gelu_bwd", dbl(x.numel()) * (6 + 2 * kX), kF * 3.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::gelu_bwd(x, dy, dx));
    cpu::gelu_bwd(x.f32(), dy.f32(), dx.f32(), x.numel());
}

void swiglu_fwd(const Tensor& z, Tensor& y) {
    supported(z, "swiglu_fwd");
    const std::int64_t f = y.shape().inner(), m = y.shape().outer();
    ML_CHECK(
        z.shape().inner() == 2 * f && z.shape().outer() == m, "swiglu_fwd: z must be [..., 2f]"
    );
    ML_PROF_KERNEL("swiglu_fwd", dbl(y.numel()) * (3 + kX), kF * 3.0 * dbl(y.numel()));
    ML_IGPU(z, igpu::swiglu_fwd(z, y));
    cpu::swiglu_fwd(z.f32(), y.f32(), as_int(m), as_int(f));
}

void swiglu_bwd(const Tensor& z, const Tensor& dy, Tensor& dz) {
    supported(z, "swiglu_bwd");
    same_shape(z, dz, "swiglu_bwd");
    const std::int64_t f = dy.shape().inner(), m = dy.shape().outer();
    ML_CHECK(
        z.shape().inner() == 2 * f && z.shape().outer() == m, "swiglu_bwd: z must be [..., 2f]"
    );
    ML_PROF_KERNEL("swiglu_bwd", dbl(dy.numel()) * (8 + kX), kF * 5.0 * dbl(dy.numel()));
    ML_IGPU(z, igpu::swiglu_bwd(z, dy, dz));
    cpu::swiglu_bwd(z.f32(), dy.f32(), dz.f32(), as_int(m), as_int(f));
}

void rglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    float         c
) {
    supported(v, "rglru_fwd");
    same_shape(v, r, "rglru_fwd");
    same_shape(v, h, "rglru_fwd");
    const LruDims s = lru_dims(v, nu, h0, "rglru_fwd");
    ML_CHECK(last.numel() == std::int64_t{s.B} * s.d, "rglru_fwd: last must be [B, d]");
    ML_PROF_KERNEL("rglru_fwd", (6.0 + kX) * dbl(v.numel()), kF * 3.0 * dbl(v.numel()));
    ML_IGPU(v, igpu::rglru_fwd(v, r, nu, h0, h, last, s.B, s.T, s.d, c));
    cpu::rglru_fwd(v.f32(), r.f32(), nu.f32(), h0.f32(), h.f32(), last.f32(), s.B, s.T, s.d, c);
}

void rglru_bwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dv,
    Tensor&       dr,
    Tensor&       dnu,
    float         c
) {
    supported(v, "rglru_bwd");
    same_shape(v, r, "rglru_bwd");
    same_shape(v, h, "rglru_bwd");
    same_shape(v, dh, "rglru_bwd");
    same_shape(v, dv, "rglru_bwd");
    same_shape(v, dr, "rglru_bwd");
    const LruDims s = lru_dims(v, nu, h0, "rglru_bwd");
    ML_PROF_KERNEL("rglru_bwd", (14.0 + kX) * dbl(v.numel()), kF * 6.0 * dbl(v.numel()));
    ML_IGPU(v, igpu::rglru_bwd(v, r, nu, h0, h, dh, dv, dr, dnu, s.B, s.T, s.d, c));
    cpu::rglru_bwd(
        v.f32(),
        r.f32(),
        nu.f32(),
        h0.f32(),
        h.f32(),
        dh.f32(),
        dv.f32(),
        dr.f32(),
        dnu.f32(),
        s.B,
        s.T,
        s.d,
        c
    );
}

namespace {
LruDims gated_lru_dims(const GatedLru& x, const Tensor& h, const Tensor& z, const char* op) {
    supported(x.u, op);
    for (const Tensor* t : {&x.i, &x.o, &h, &z}) {
        same_shape(x.u, *t, op);
    }
    const bool    cplx = x.theta.defined();
    const LruDims s    = lru_dims(x.r, x.nu, x.h0, op, cplx ? 2 : 1);
    const int     W    = cplx ? 2 * s.d : s.d;
    ML_CHECK(
        x.u.numel() == std::int64_t{s.B} * s.T * W && (!cplx || x.theta.numel() == s.d),
        std::string(op) + ": expected u [B, T, d], or [B, T, 2 d] with theta [d]"
    );
    ML_CHECK(
        x.bi.numel() == W && x.bo.numel() == W && x.br.numel() == s.d,
        std::string(op) + ": the biases must be as wide as their gates"
    );
    return s;
}
cpu::GatedLruArgs gated_lru_args(const GatedLru& x, const LruDims& s) {
    return {
        x.u.f32(),
        x.i.f32(),
        x.r.f32(),
        x.o.f32(),
        x.bi.f32(),
        x.br.f32(),
        x.bo.f32(),
        x.nu.f32(),
        x.theta.defined() ? x.theta.f32() : nullptr,
        x.h0.f32(),
        s.B,
        s.T,
        s.d,
        x.c
    };
}
}  // namespace

void gated_lru_fwd(const GatedLru& x, Tensor& h, Tensor& last, Tensor& z) {
    const LruDims s = gated_lru_dims(x, h, z, "gated_lru_fwd");
    same_numel(x.h0, last, "gated_lru_fwd");
    const bool   cplx = x.theta.defined();
    const double n = dbl(x.r.numel()), bytes = kF * (cplx ? 11.0 : 6.0) * n;
    ML_PROF_KERNEL("gated_lru_fwd", (cplx ? 25.0 + 10 * kX : 11.0 + 5 * kX) * n, bytes);
    ML_IGPU(x.u, igpu::gated_lru_fwd(x, h, last, z, s.B, s.T, s.d));
    cpu::gated_lru_fwd(gated_lru_args(x, s), h.f32(), last.f32(), z.f32());
}

void gated_lru_bwd(const GatedLru& x, const Tensor& h, const Tensor& dz, GatedLruGrads& grad) {
    const LruDims s = gated_lru_dims(x, h, dz, "gated_lru_bwd");
    same_shape(x.u, grad.u, "gated_lru_bwd");
    same_shape(x.i, grad.i, "gated_lru_bwd");
    same_shape(x.r, grad.r, "gated_lru_bwd");
    same_shape(x.o, grad.o, "gated_lru_bwd");
    same_numel(x.bi, grad.bi, "gated_lru_bwd");
    same_numel(x.br, grad.br, "gated_lru_bwd");
    same_numel(x.bo, grad.bo, "gated_lru_bwd");
    same_numel(x.nu, grad.nu, "gated_lru_bwd");
    const bool cplx = x.theta.defined();
    if (cplx) {
        same_numel(x.theta, grad.theta, "gated_lru_bwd");
    }
    const double n = dbl(x.r.numel()), bytes = kF * (cplx ? 18.0 : 10.0) * n;
    ML_PROF_KERNEL("gated_lru_bwd", (cplx ? 85.0 + 10 * kX : 33.0 + 6 * kX) * n, bytes);
    ML_IGPU(x.u, igpu::gated_lru_bwd(x, h, dz, grad, s.B, s.T, s.d));
    cpu::gated_lru_bwd(
        gated_lru_args(x, s),
        h.f32(),
        dz.f32(),
        {grad.u.f32(),
         grad.i.f32(),
         grad.r.f32(),
         grad.o.f32(),
         grad.bi.f32(),
         grad.br.f32(),
         grad.bo.f32(),
         grad.nu.f32(),
         cplx ? grad.theta.f32() : nullptr}
    );
}

void lru_fwd(const Tensor& x, const Tensor& nu, const Tensor& h0, Tensor& h, Tensor& last) {
    supported(x, "lru_fwd");
    same_shape(x, h, "lru_fwd");
    const LruDims s = lru_dims(x, nu, h0, "lru_fwd");
    ML_CHECK(last.numel() == std::int64_t{s.B} * s.d, "lru_fwd: last must be [B, d]");
    ML_PROF_KERNEL("lru_fwd", 3.0 * dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::lru_fwd(x, nu, h0, h, last, s.B, s.T, s.d));
    cpu::lru_fwd(x.f32(), nu.f32(), h0.f32(), h.f32(), last.f32(), s.B, s.T, s.d);
}

void lru_bwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dx,
    Tensor&       dnu
) {
    supported(x, "lru_bwd");
    same_shape(x, h, "lru_bwd");
    same_shape(x, dh, "lru_bwd");
    same_shape(x, dx, "lru_bwd");
    const LruDims s = lru_dims(x, nu, h0, "lru_bwd");
    ML_PROF_KERNEL("lru_bwd", 7.0 * dbl(x.numel()), kF * 4.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::lru_bwd(x, nu, h0, h, dh, dx, dnu, s.B, s.T, s.d));
    cpu::lru_bwd(
        x.f32(), nu.f32(), h0.f32(), h.f32(), dh.f32(), dx.f32(), dnu.f32(), s.B, s.T, s.d
    );
}

namespace {
LruDims clru_dims(
    const Tensor& x, const Tensor& nu, const Tensor& theta, const Tensor& h0, const char* op
) {
    supported(x, op);
    ML_CHECK(
        x.shape().rank() == 3 && x.shape()[2] == 2 * nu.numel() && theta.numel() == nu.numel(),
        std::string(op) + ": expected x [B, T, 2w], nu [w], theta [w], got x " + x.shape().str()
    );
    ML_CHECK(h0.numel() == x.shape()[0] * x.shape()[2], std::string(op) + ": h0 must be [B, 2w]");
    return {as_int(x.shape()[0]), as_int(x.shape()[1]), as_int(nu.numel())};
}
}  // namespace

void clru_fwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last
) {
    const LruDims s = clru_dims(x, nu, theta, h0, "clru_fwd");
    same_shape(x, h, "clru_fwd");
    same_numel(h0, last, "clru_fwd");
    ML_PROF_KERNEL("clru_fwd", 5.0 * dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::clru_fwd(x, nu, theta, h0, h, last, s.B, s.T, s.d));
    cpu::clru_fwd(x.f32(), nu.f32(), theta.f32(), h0.f32(), h.f32(), last.f32(), s.B, s.T, s.d);
}

void clru_bwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dx,
    Tensor&       dnu,
    Tensor&       dtheta
) {
    const LruDims s = clru_dims(x, nu, theta, h0, "clru_bwd");
    same_shape(x, h, "clru_bwd");
    same_shape(x, dh, "clru_bwd");
    same_shape(x, dx, "clru_bwd");
    ML_PROF_KERNEL("clru_bwd", 11.0 * dbl(x.numel()), kF * 4.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::clru_bwd(x, nu, theta, h0, h, dh, dx, dnu, dtheta, s.B, s.T, s.d));
    cpu::clru_bwd(
        x.f32(),
        nu.f32(),
        theta.f32(),
        h0.f32(),
        h.f32(),
        dh.f32(),
        dx.f32(),
        dnu.f32(),
        dtheta.f32(),
        s.B,
        s.T,
        s.d
    );
}

void embedding_fwd(const Tensor& ids, const Tensor& w, Tensor& y) {
    supported(ids, "embedding_fwd");
    ML_CHECK(ids.dtype() == DType::I32, "embedding_fwd: ids must be I32");
    const int          d     = as_int(w.shape().inner());
    const int          vocab = as_int(w.shape().outer());
    const std::int64_t n     = ids.numel();
    ML_CHECK(y.numel() == n * d, "embedding_fwd: output " + y.shape().str());
    for (std::int64_t i = 0; i < n && !on_igpu(ids); ++i) {  // GPU: ids outside -> zero rows
        ML_CHECK(
            ids.i32()[i] >= 0 && ids.i32()[i] < vocab,
            "embedding_fwd: id " + std::to_string(ids.i32()[i]) + " outside vocab "
                + std::to_string(vocab)
        );
    }
    ML_PROF_KERNEL("embedding_fwd", 0.0, kF * (2.0 * dbl(n) * d + dbl(n)));
    ML_IGPU(ids, igpu::embedding_fwd(ids, w, y, as_int(n), d, vocab));
    cpu::embedding_fwd(ids.i32(), w.f32(), y.f32(), n, d, vocab);
}

void embedding_bwd(const Tensor& ids, const Tensor& dy, Tensor& dw) {
    supported(ids, "embedding_bwd");
    const int          d = as_int(dw.shape().inner());
    const std::int64_t n = ids.numel();
    ML_CHECK(dy.numel() == n * d, "embedding_bwd: gradient " + dy.shape().str());
    ML_PROF_KERNEL("embedding_bwd", dbl(n) * d, kF * (3.0 * dbl(n) * d + dbl(n)));
    ML_IGPU(ids, igpu::embedding_bwd(ids, dy, dw, as_int(n), d, as_int(dw.shape().outer())));
    cpu::embedding_bwd(ids.i32(), dy.f32(), dw.f32(), n, d);
}

float bce(const Tensor& p, const Tensor& target, const Tensor& mask, Tensor& dp, float weight) {
    supported(p, "bce");
    same_numel(p, target, "bce");
    same_numel(p, dp, "bce");
    if (mask.defined()) {
        same_numel(p, mask, "bce");
    }
    ML_PROF_KERNEL("bce", (2 * kX + 6) * dbl(p.numel()), kF * 4.0 * dbl(p.numel()));
    ML_IGPU_RET(p, igpu::bce(p, target, mask, dp, weight));
    return static_cast<float>(cpu::bce(
        p.f32(), target.f32(), mask.defined() ? mask.f32() : nullptr, dp.f32(), p.numel(), weight
    ));
}

float binary_accuracy(const Tensor& p, const Tensor& target, const Tensor& mask) {
    supported(p, "binary_accuracy");
    same_numel(p, target, "binary_accuracy");
    ML_PROF_KERNEL("binary_accuracy", dbl(p.numel()), kF * 2.0 * dbl(p.numel()));
    ML_IGPU_RET(p, igpu::binary_accuracy(p, target, mask));
    return static_cast<float>(cpu::binary_accuracy(
        p.f32(), target.f32(), mask.defined() ? mask.f32() : nullptr, p.numel()
    ));
}

float softmax_xent(
    const Tensor& logits, const Tensor& target, const Tensor& mask, Tensor& dlogits, float weight
) {
    supported(logits, "softmax_xent");
    same_shape(logits, dlogits, "softmax_xent");
    ML_CHECK(target.dtype() == DType::I32, "softmax_xent: target must be I32");
    const std::int64_t m = logits.shape().outer();
    const int          V = as_int(logits.shape().inner());
    ML_CHECK(target.numel() == m, "softmax_xent: target " + target.shape().str());
    if (mask.defined()) {
        ML_CHECK(mask.numel() == m, "softmax_xent: mask " + mask.shape().str());
    }
    for (std::int64_t i = 0; i < m && !on_igpu(target); ++i) {
        ML_CHECK(target.i32()[i] >= 0 && target.i32()[i] < V, "softmax_xent: target out of range");
    }
    const double n = dbl(logits.numel());
    ML_PROF_KERNEL("softmax_xent", n * (kX + 4), kF * (2.0 * n + 2.0 * dbl(m)));
    ML_IGPU_RET(logits, igpu::softmax_xent(logits, target, mask, dlogits, as_int(m), V, weight));
    return static_cast<float>(cpu::softmax_xent(
        logits.f32(),
        target.i32(),
        mask.defined() ? mask.f32() : nullptr,
        dlogits.f32(),
        m,
        V,
        weight
    ));
}

void weighted_xent(
    const Tensor& logits, const Tensor& target, const Tensor& weight, Tensor& nll, Tensor& dlogits
) {
    supported(logits, "weighted_xent");
    ML_CHECK(target.dtype() == DType::I32, "weighted_xent: target must be I32");
    const std::int64_t m = logits.shape().outer();
    const int          V = as_int(logits.shape().inner());
    ML_CHECK(target.numel() == m, "weighted_xent: target " + target.shape().str());
    ML_CHECK(nll.numel() == m, "weighted_xent: nll " + nll.shape().str());
    const bool grad = dlogits.defined();
    if (grad) {
        same_shape(logits, dlogits, "weighted_xent");
        ML_CHECK(weight.defined() && weight.numel() == m, "weighted_xent: one weight per row");
    }
    for (std::int64_t i = 0; i < m && !on_igpu(target); ++i) {
        ML_CHECK(target.i32()[i] >= 0 && target.i32()[i] < V, "weighted_xent: target out of range");
    }
    const double n = dbl(logits.numel());
    ML_PROF_KERNEL("weighted_xent", n * (kX + 4), kF * ((grad ? 2.0 : 1.0) * n + 2.0 * dbl(m)));
    ML_IGPU(logits, igpu::weighted_xent(logits, target, weight, nll, dlogits, as_int(m), V));
    cpu::weighted_xent(
        logits.f32(),
        target.i32(),
        grad ? weight.f32() : nullptr,
        nll.f32(),
        grad ? dlogits.f32() : nullptr,
        m,
        V
    );
}

float token_accuracy(const Tensor& logits, const Tensor& target, const Tensor& mask) {
    supported(logits, "token_accuracy");
    const std::int64_t m = logits.shape().outer();
    ML_CHECK(target.numel() == m, "token_accuracy: target " + target.shape().str());
    ML_PROF_KERNEL("token_accuracy", dbl(logits.numel()), kF * dbl(logits.numel()));
    ML_IGPU_RET(
        logits,
        igpu::token_accuracy(logits, target, mask, as_int(m), as_int(logits.shape().inner()))
    );
    return static_cast<float>(cpu::token_accuracy(
        logits.f32(),
        target.i32(),
        mask.defined() ? mask.f32() : nullptr,
        m,
        as_int(logits.shape().inner())
    ));
}

float sequence_accuracy(const Tensor& logits, const Tensor& target, const Tensor& mask) {
    supported(logits, "sequence_accuracy");
    const Shape& s = logits.shape();
    ML_CHECK(s.rank() == 3, "sequence_accuracy: logits must be [B, T, V], got " + s.str());
    ML_CHECK(target.numel() == s[0] * s[1], "sequence_accuracy: target " + target.shape().str());
    ML_PROF_KERNEL("sequence_accuracy", dbl(logits.numel()), kF * dbl(logits.numel()));
    ML_IGPU_RET(
        logits,
        igpu::sequence_accuracy(logits, target, mask, as_int(s[0]), as_int(s[1]), as_int(s[2]))
    );
    return static_cast<float>(cpu::sequence_accuracy(
        logits.f32(),
        target.i32(),
        mask.defined() ? mask.f32() : nullptr,
        as_int(s[0]),
        as_int(s[1]),
        as_int(s[2])
    ));
}

void fill(Tensor& x, float v) {
    supported(x, "fill");
    ML_PROF_KERNEL("fill", 0.0, kF * dbl(x.numel()));
    ML_IGPU(x, igpu::fill(x, v));
    cpu::fill(x.f32(), x.numel(), v);
}

void copy(const Tensor& src, Tensor& dst) {
    supported(src, "copy");
    ML_CHECK(
        src.bytes() == dst.bytes() && src.dtype() == dst.dtype(), "copy: shape / dtype mismatch"
    );
    ML_PROF_KERNEL("copy", 0.0, 2.0 * static_cast<double>(src.bytes()));
#ifdef ML_HAVE_IGPU
    if (on_igpu(src) && on_igpu(dst) && src.bytes() % 4 == 0) {
        ::ml::prof::on_gpu();
        igpu::copy(src, dst);
        return;
    }
#endif
    std::memcpy(dst.raw(), src.raw(), src.bytes());  // CPU, or across devices (zero-copy)
}

void scale_by(Tensor& x, const Tensor& s) {
    supported(x, "scale_by");
    ML_CHECK(s.numel() == 1, "scale_by: scale must have one element");
    ML_PROF_KERNEL("scale_by", dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::scale_by(x, s));
    cpu::scale(x.f32(), x.numel(), s.f32()[0]);
}

void dot_acc(const Tensor& x, const Tensor& y, Tensor& out) {
    supported(x, "dot_acc");
    same_numel(x, y, "dot_acc");
    ML_CHECK(out.numel() == 1, "dot_acc: output must have one element");
    ML_PROF_KERNEL("dot_acc", 2.0 * dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::dot_acc(x, y, out));
    out.f32()[0] += static_cast<float>(cpu::dot(x.f32(), y.f32(), x.numel()));
}

void adam_multi(const std::vector<AdamItem>& items, const cpu::AdamArgs& a) {
    if (items.empty()) {
        return;
    }
    double n = 0;
    for (const AdamItem& it : items) {
        supported(*it.w, "adam_multi");
        same_numel(*it.w, *it.g, "adam_multi");
        n += dbl(it.w->numel());
    }
    ML_PROF_KERNEL("adam_multi", (12.0 + kX) * n, kF * 8.0 * n);
    ML_IGPU(*items[0].w, igpu::adam_multi(items, a));
    for (const AdamItem& it : items) {
        cpu::AdamArgs b = a;
        b.weight_decay  = it.decay ? a.weight_decay : 0.0F;
        cpu::adam_step(it.w->f32(), it.g->f32(), it.m->f32(), it.v->f32(), it.w->numel(), b);
        cpu::fill(it.g->f32(), it.g->numel(), 0.0F);
    }
}

void sum_squares_acc(const std::vector<const Tensor*>& xs, Tensor& out) {
    ML_CHECK(out.numel() == 1, "sum_squares_acc: output must have one element");
    if (xs.empty()) {
        return;
    }
    double n = 0;
    for (const Tensor* x : xs) {
        supported(*x, "sum_squares_acc");
        n += dbl(x->numel());
    }
    ML_PROF_KERNEL("sum_squares_acc", 2.0 * n, kF * n);
    ML_IGPU(out, igpu::sum_squares_acc(xs, out));
    double s = 0;
    for (const Tensor* x : xs) {
        s += cpu::sum_squares(x->f32(), x->numel());
    }
    out.f32()[0] += static_cast<float>(s);
}

void adam_step(Tensor& w, const Tensor& g, Tensor& m, Tensor& v, const cpu::AdamArgs& a) {
    supported(w, "adam_step");
    same_numel(w, g, "adam_step");
    const double n = dbl(w.numel());
    ML_PROF_KERNEL("adam_step", (12.0 + kX) * n, kF * 7.0 * n);
    ML_IGPU(w, igpu::adam_step(w, g, m, v, a));
    cpu::adam_step(w.f32(), g.f32(), m.f32(), v.f32(), w.numel(), a);
}

void sphere_project(const Tensor& w, Tensor& g, bool by_cols) {
    supported(w, "sphere_project");
    const int    rows = as_int(w.shape().outer()), cols = as_int(w.shape().inner());
    const double n = dbl(w.numel());
    ML_PROF_KERNEL("sphere_project", 4.0 * n, kF * 3.0 * n);
    ML_IGPU(w, igpu::sphere_project(w, g, rows, cols, by_cols));
    cpu::sphere_project(w.f32(), g.f32(), rows, cols, by_cols);
}

void sphere_normalize(Tensor& w, bool by_cols) {
    supported(w, "sphere_normalize");
    const int    rows = as_int(w.shape().outer()), cols = as_int(w.shape().inner());
    const double n = dbl(w.numel());
    ML_PROF_KERNEL("sphere_normalize", 3.0 * n, kF * 2.0 * n);
    ML_IGPU(w, igpu::sphere_normalize(w, rows, cols, by_cols));
    cpu::sphere_normalize(w.f32(), rows, cols, by_cols);
}

void sphere_adam(const std::vector<SphereAdamItem>& items, const cpu::AdamArgs& a) {
    if (items.empty()) {
        return;
    }
    double n = 0;
    for (const SphereAdamItem& it : items) {
        supported(*it.w, "sphere_adam");
        same_numel(*it.w, *it.g, "sphere_adam");
        n += dbl(it.w->numel());
    }
    ML_PROF_KERNEL("sphere_adam", (19.0 + kX) * n, kF * 8.0 * n);
    ML_IGPU(*items[0].w, igpu::sphere_adam(items, a));
    cpu::AdamArgs b = a;
    b.weight_decay  = 0.0F;
    for (const SphereAdamItem& it : items) {
        const int rows = as_int(it.w->shape().outer()), cols = as_int(it.w->shape().inner());
        cpu::sphere_project(it.w->f32(), it.g->f32(), rows, cols, it.by_cols);
        cpu::adam_step(it.w->f32(), it.g->f32(), it.m->f32(), it.v->f32(), it.w->numel(), b);
        cpu::sphere_normalize(it.w->f32(), rows, cols, it.by_cols);
        cpu::fill(it.g->f32(), it.g->numel(), 0.0F);
    }
}

void scale(Tensor& x, float a) {
    supported(x, "scale");
    ML_PROF_KERNEL("scale", dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::scale(x, a));
    cpu::scale(x.f32(), x.numel(), a);
}

void axpy(const Tensor& x, Tensor& y, float a) {
    supported(x, "axpy");
    same_numel(x, y, "axpy");
    ML_PROF_KERNEL("axpy", 2.0 * dbl(x.numel()), kF * 3.0 * dbl(x.numel()));
    ML_IGPU(x, igpu::axpy(x, y, a));
    cpu::axpy(x.f32(), y.f32(), x.numel(), a);
}

double dot(const Tensor& x, const Tensor& y) {
    supported(x, "dot");
    same_numel(x, y, "dot");
    ML_PROF_KERNEL("dot", 2.0 * dbl(x.numel()), kF * 2.0 * dbl(x.numel()));
    ML_IGPU_RET(x, igpu::dot(x, y));
    return cpu::dot(x.f32(), y.f32(), x.numel());
}

double sum_squares(const Tensor& x) {
    supported(x, "sum_squares");
    ML_PROF_KERNEL("sum_squares", 2.0 * dbl(x.numel()), kF * dbl(x.numel()));
    ML_IGPU_RET(x, igpu::dot(x, x));
    return cpu::sum_squares(x.f32(), x.numel());
}

}  // namespace ml::ops
