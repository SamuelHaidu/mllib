// Reference CPU kernels. Plain loops written so the compiler vectorizes the inner loop
// (contiguous axpy / dot). Faster variants (blocked GEMM, oneDNN, int8 VNNI) replace these
// behind the same signatures.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#include "ml/kernels/cpu.hpp"

namespace ml::cpu {

namespace {
inline std::size_t z(std::int64_t i) {
    return static_cast<std::size_t>(i);
}
}  // namespace

void gemm(
    const float* a, const float* b, float* c, int m, int n, int k, bool ta, bool tb, bool acc
) {
    if (!tb) {
        // c[i, :] += A(i, p) * b[p, :]: contiguous axpy over the row of B
        for (int i = 0; i < m; ++i) {
            float* crow = c + z(i) * z(n);
            if (!acc) {
                std::memset(crow, 0, z(n) * sizeof(float));
            }
            for (int p = 0; p < k; ++p) {
                const float  aip  = ta ? a[z(p) * z(m) + z(i)] : a[z(i) * z(k) + z(p)];
                const float* brow = b + z(p) * z(n);
                for (int j = 0; j < n; ++j) {
                    crow[j] += aip * brow[j];
                }
            }
        }
        return;
    }
    // tb: c[i, j] = sum_p A(i, p) b[j, p]: dot products over contiguous rows of B
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            const float* brow = b + z(j) * z(k);
            float        s    = 0;
            if (!ta) {
                const float* arow = a + z(i) * z(k);
                for (int p = 0; p < k; ++p) {
                    s += arow[p] * brow[p];
                }
            } else {
                for (int p = 0; p < k; ++p) {
                    s += a[z(p) * z(m) + z(i)] * brow[p];
                }
            }
            float& out = c[z(i) * z(n) + z(j)];
            out        = acc ? out + s : s;
        }
    }
}

void add_row_vector(float* y, const float* v, int m, int n) {
    for (int i = 0; i < m; ++i) {
        float* row = y + z(i) * z(n);
        for (int j = 0; j < n; ++j) {
            row[j] += v[j];
        }
    }
}

void col_sums(const float* x, float* out, int m, int n) {
    for (int i = 0; i < m; ++i) {
        const float* row = x + z(i) * z(n);
        for (int j = 0; j < n; ++j) {
            out[j] += row[j];
        }
    }
}

void sigmoid_fwd(const float* x, float* y, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        y[i] = 1.0F / (1.0F + std::exp(-x[i]));
    }
}

void sigmoid_bwd(const float* y, const float* dy, float* dx, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        dx[i] = dy[i] * y[i] * (1.0F - y[i]);
    }
}

double bce(
    const float* p, const float* t, const float* mask, float* dp, std::int64_t n, float weight
) {
    constexpr float kEps  = 1e-7F;
    double          count = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        count += mask ? (mask[i] != 0 ? 1 : 0) : 1;
    }
    if (count == 0) {
        std::fill(dp, dp + n, 0.0F);
        return 0;
    }
    const auto g    = static_cast<float>(weight / count);
    double     loss = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (mask && mask[i] == 0) {
            dp[i] = 0;
            continue;
        }
        const float q = std::clamp(p[i], kEps, 1.0F - kEps);
        loss -= t[i] * std::log(q) + (1.0F - t[i]) * std::log(1.0F - q);
        dp[i] = g * (q - t[i]) / (q * (1.0F - q));
    }
    return loss / count;
}

double binary_accuracy(const float* p, const float* t, const float* mask, std::int64_t n) {
    double hit = 0, count = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (mask && mask[i] == 0) {
            continue;
        }
        count += 1;
        hit += ((p[i] >= 0.5F) == (t[i] >= 0.5F)) ? 1 : 0;
    }
    return count == 0 ? 0 : hit / count;
}

void sphere_normalize(float* w, int rows, int cols, bool by_cols) {
    if (by_cols) {
        for (int j = 0; j < cols; ++j) {
            double s = 0;
            for (int i = 0; i < rows; ++i) {
                s += static_cast<double>(w[z(i) * z(cols) + z(j)]) * w[z(i) * z(cols) + z(j)];
            }
            const auto inv = static_cast<float>(1.0 / std::sqrt(std::max(s, 1e-24)));
            for (int i = 0; i < rows; ++i) {
                w[z(i) * z(cols) + z(j)] *= inv;
            }
        }
        return;
    }
    for (int i = 0; i < rows; ++i) {
        float* r = w + z(i) * z(cols);
        double s = 0;
        for (int j = 0; j < cols; ++j) {
            s += static_cast<double>(r[j]) * r[j];
        }
        const auto inv = static_cast<float>(1.0 / std::sqrt(std::max(s, 1e-24)));
        for (int j = 0; j < cols; ++j) {
            r[j] *= inv;
        }
    }
}

void sphere_project(const float* w, float* g, int rows, int cols, bool by_cols) {
    if (by_cols) {
        for (int j = 0; j < cols; ++j) {
            double d = 0;
            for (int i = 0; i < rows; ++i) {
                d += static_cast<double>(w[z(i) * z(cols) + z(j)]) * g[z(i) * z(cols) + z(j)];
            }
            for (int i = 0; i < rows; ++i) {
                g[z(i) * z(cols) + z(j)] -= static_cast<float>(d) * w[z(i) * z(cols) + z(j)];
            }
        }
        return;
    }
    for (int i = 0; i < rows; ++i) {
        const float* wr = w + z(i) * z(cols);
        float*       gr = g + z(i) * z(cols);
        double       d  = 0;
        for (int j = 0; j < cols; ++j) {
            d += static_cast<double>(wr[j]) * gr[j];
        }
        for (int j = 0; j < cols; ++j) {
            gr[j] -= static_cast<float>(d) * wr[j];
        }
    }
}

void adam_step(float* w, const float* g, float* m, float* v, std::int64_t n, const AdamArgs& a) {
    const float decay = 1.0F - a.lr * a.weight_decay;
    for (std::int64_t i = 0; i < n; ++i) {
        m[i]          = a.beta1 * m[i] + (1.0F - a.beta1) * g[i];
        v[i]          = a.beta2 * v[i] + (1.0F - a.beta2) * g[i] * g[i];
        const float u = (m[i] / a.bias1) / (std::sqrt(v[i] / a.bias2) + a.eps);
        w[i]          = w[i] * decay - a.lr * u;
    }
}

void mul_row_vector(float* y, const float* v, int m, int n) {
    for (int i = 0; i < m; ++i) {
        float* row = y + z(i) * z(n);
        for (int j = 0; j < n; ++j) {
            row[j] *= v[j];
        }
    }
}

void col_dots(const float* a, const float* b, float* out, int m, int n) {
    for (int i = 0; i < m; ++i) {
        const float* ra = a + z(i) * z(n);
        const float* rb = b + z(i) * z(n);
        for (int j = 0; j < n; ++j) {
            out[j] += ra[j] * rb[j];
        }
    }
}

void normalize_rows_fwd(const float* x, float* y, float* inv, int m, int n) {
    for (int i = 0; i < m; ++i) {
        const float* rx = x + z(i) * z(n);
        float*       ry = y + z(i) * z(n);
        float        ss = 0;
        for (int j = 0; j < n; ++j) {
            ss += rx[j] * rx[j];
        }
        const float iv = 1.0F / std::sqrt(ss + 1e-12F);
        inv[i]         = iv;
        for (int j = 0; j < n; ++j) {
            ry[j] = rx[j] * iv;
        }
    }
}

void normalize_rows_bwd(
    const float* y, const float* inv, const float* dy, float* dx, int m, int n
) {
    for (int i = 0; i < m; ++i) {
        const float* ry  = y + z(i) * z(n);
        const float* rdy = dy + z(i) * z(n);
        float*       rdx = dx + z(i) * z(n);
        float        yd  = 0;
        for (int j = 0; j < n; ++j) {
            yd += ry[j] * rdy[j];
        }
        for (int j = 0; j < n; ++j) {
            rdx[j] = (rdy[j] - ry[j] * yd) * inv[i];
        }
    }
}

double sum_squares(const float* x, std::int64_t n) {
    double s = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        s += static_cast<double>(x[i]) * x[i];
    }
    return s;
}

void scale(float* x, std::int64_t n, float a) {
    for (std::int64_t i = 0; i < n; ++i) {
        x[i] *= a;
    }
}

void fill(float* x, std::int64_t n, float v) {
    std::fill(x, x + n, v);
}

void axpy(const float* x, float* y, std::int64_t n, float a) {
    for (std::int64_t i = 0; i < n; ++i) {
        y[i] += a * x[i];
    }
}

double dot(const float* x, const float* y, std::int64_t n) {
    double s = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        s += static_cast<double>(x[i]) * y[i];
    }
    return s;
}

// ---- nGPT ------------------------------------------------------------------------------------

void softplus_fwd(const float* u, float* y, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        const float x = u[i];
        y[i]          = x > 20.0F ? x : std::log1p(std::exp(x));
    }
}

void softplus_bwd(const float* u, const float* dy, float* du, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        du[i] = dy[i] / (1.0F + std::exp(-u[i]));
    }
}

namespace {
float softplus1(float x) {
    return x > 20.0F ? x : std::log1p(std::exp(x));
}
float sigmoid1(float x) {
    return 1.0F / (1.0F + std::exp(-x));
}
}  // namespace

void temperature_fwd(
    const float* c, const float* g, const float* b, float* u, float* t, int m, int groups
) {
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < groups; ++j) {
            const std::size_t at = z(r) * z(groups) + z(j);
            u[at]                = g[j] * c[at];
            t[at]                = softplus1(u[at]) + softplus1(b[j]);
        }
    }
}

void temperature_bwd(
    const float* c,
    const float* u,
    const float* g,
    const float* b,
    const float* dt,
    float*       dc,
    float*       dg,
    float*       db,
    int          m,
    int          groups
) {
    for (int j = 0; j < groups; ++j) {
        double sd = 0, sdc = 0;
        for (int r = 0; r < m; ++r) {
            const std::size_t at = z(r) * z(groups) + z(j);
            const float       du = dt[at] * sigmoid1(u[at]);
            sd += dt[at];
            sdc += static_cast<double>(du) * c[at];
            dc[at] = du * g[j];
        }
        db[j] += static_cast<float>(static_cast<double>(sigmoid1(b[j])) * sd);
        dg[j] += static_cast<float>(sdc);
    }
}

void sincos_fwd(
    const float* zin,
    const float* t,
    const float* kappa,
    float*       y,
    int          m,
    int          groups,
    int          P,
    int          seq,
    float        rope_theta
) {
    constexpr float                 kPi   = 3.14159265358979F;
    const int                       width = groups * 2 * P;
    thread_local std::vector<float> freq, e;
    freq.resize(z(P));
    e.resize(z(P));
    for (int i = 0; i < P; ++i) {
        freq[z(i)] = std::pow(rope_theta, -static_cast<float>(i) / static_cast<float>(P));
    }
    for (int r = 0; r < m; ++r) {
        const float pos = seq > 0 ? static_cast<float>(r % seq) : 0.0F;
        for (int g = 0; g < groups; ++g) {
            const float* za = zin + z(r) * z(width) + z(g) * z(2 * P);
            const float* zr = za + P;
            float*       ys = y + z(r) * z(width) + z(g) * z(2 * P);
            float*       yc = ys + P;
            const float  tg = t[z(r) * z(groups) + z(g)];
            float        mx = -3.4e38F;
            for (int i = 0; i < P; ++i) {
                mx = std::max(mx, tg * zr[i]);
            }
            float sum = 0;
            for (int i = 0; i < P; ++i) {
                e[z(i)] = std::exp(tg * zr[i] - mx);
                sum += e[z(i)];
            }
            const float inv = 1.0F / sum;
            const float kp  = kappa[g] * kPi;
            for (int i = 0; i < P; ++i) {
                const float rad = std::sqrt(e[z(i)] * inv);
                const float th  = kp * za[i] + pos * freq[z(i)];
                ys[i]           = rad * std::sin(th);
                yc[i]           = rad * std::cos(th);
            }
        }
    }
}

void sincos_bwd(
    const float* zin,
    const float* t,
    const float* kappa,
    const float* y,
    const float* dy,
    float*       dz,
    float*       dt,
    float*       dkappa,
    int          m,
    int          groups,
    int          P
) {
    // With ys = r sin(th), yc = r cos(th), p = r^2:
    //   dth_i = dys_i yc_i - dyc_i ys_i
    //   g_i   = (dys_i ys_i + dyc_i yc_i) / 2      (= p_i dL/dp_i)
    //   ds_i  = g_i - p_i sum_j g_j                (softmax backward)
    constexpr float kPi   = 3.14159265358979F;
    const int       width = groups * 2 * P;
    for (int r = 0; r < m; ++r) {
        for (int g = 0; g < groups; ++g) {
            const std::size_t o   = z(r) * z(width) + z(g) * z(2 * P);
            const float*      za  = zin + o;
            const float*      zr  = za + P;
            const float*      ys  = y + o;
            const float*      yc  = ys + P;
            const float*      dys = dy + o;
            const float*      dyc = dys + P;
            float*            dza = dz + o;
            float*            dzr = dza + P;
            const float       tg  = t[z(r) * z(groups) + z(g)];
            const float       kp  = kappa[g] * kPi;
            float             gs = 0, dk = 0;
            for (int i = 0; i < P; ++i) {
                const float dth = dys[i] * yc[i] - dyc[i] * ys[i];
                dza[i]          = kp * dth;
                dk += kPi * za[i] * dth;
                gs += 0.5F * (dys[i] * ys[i] + dyc[i] * yc[i]);
            }
            float dtg = 0;
            for (int i = 0; i < P; ++i) {
                const float p  = ys[i] * ys[i] + yc[i] * yc[i];
                const float ds = 0.5F * (dys[i] * ys[i] + dyc[i] * yc[i]) - p * gs;
                dzr[i]         = tg * ds;
                dtg += zr[i] * ds;
            }
            dt[z(r) * z(groups) + z(g)] = dtg;
            dkappa[g] += dk;
        }
    }
}

void stream_update_fwd(
    const float* h, const float* y, const float* alpha, float* out, float* inv, int m, int d
) {
    for (int r = 0; r < m; ++r) {
        const float* hr = h + z(r) * z(d);
        const float* yr = y + z(r) * z(d);
        float*       o  = out + z(r) * z(d);
        float        ss = 0;
        for (int i = 0; i < d; ++i) {
            const float a = 1.0F / (1.0F + std::exp(-alpha[i]));
            o[i]          = hr[i] + a * (yr[i] - hr[i]);
            ss += o[i] * o[i];
        }
        const float iv = 1.0F / std::sqrt(ss + 1e-12F);
        inv[r]         = iv;
        for (int i = 0; i < d; ++i) {
            o[i] *= iv;
        }
    }
}

void stream_update_bwd(
    const float* h,
    const float* y,
    const float* alpha,
    const float* out,
    const float* inv,
    const float* dout,
    float*       dh,
    float*       dy,
    float*       dalpha,
    int          m,
    int          d
) {
    for (int r = 0; r < m; ++r) {
        const std::size_t o  = z(r) * z(d);
        float             od = 0;
        for (int i = 0; i < d; ++i) {
            od += out[o + z(i)] * dout[o + z(i)];
        }
        for (int i = 0; i < d; ++i) {
            const float a    = 1.0F / (1.0F + std::exp(-alpha[i]));
            const float dpre = (dout[o + z(i)] - out[o + z(i)] * od) * inv[r];
            dh[o + z(i)]     = dpre * (1.0F - a);
            dy[o + z(i)]     = dpre * a;
            dalpha[i] += dpre * (y[o + z(i)] - h[o + z(i)]) * a * (1.0F - a);
        }
    }
}

void attention_fwd(
    const float* q,
    const float* k,
    const float* v,
    const float* tau,
    float*       o,
    float*       probs,
    int          B,
    int          T,
    int          H,
    int          dh,
    int          window
) {
    const int d = H * dh;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < T; ++i) {
                const float* qi = q + (z(b) * z(T) + z(i)) * z(d) + z(h) * z(dh);
                float*       p  = probs + ((z(b) * z(H) + z(h)) * z(T) + z(i)) * z(T);
                const int    lo = window > 0 ? std::max(0, i - window + 1) : 0;
                float        mx = -3.4e38F;
                for (int j = lo; j <= i; ++j) {
                    const float* kj = k + (z(b) * z(T) + z(j)) * z(d) + z(h) * z(dh);
                    float        s  = 0;
                    for (int e = 0; e < dh; ++e) {
                        s += qi[e] * kj[e];
                    }
                    p[j] = tau[h] * s;
                    mx   = std::max(mx, p[j]);
                }
                float sum = 0;
                for (int j = lo; j <= i; ++j) {
                    p[j] = std::exp(p[j] - mx);
                    sum += p[j];
                }
                const float inv = 1.0F / sum;
                float*      oi  = o + (z(b) * z(T) + z(i)) * z(d) + z(h) * z(dh);
                std::fill(oi, oi + dh, 0.0F);
                for (int j = lo; j <= i; ++j) {
                    p[j] *= inv;
                    const float* vj = v + (z(b) * z(T) + z(j)) * z(d) + z(h) * z(dh);
                    for (int e = 0; e < dh; ++e) {
                        oi[e] += p[j] * vj[e];
                    }
                }
            }
        }
    }
}

void attention_bwd(
    const float* q,
    const float* k,
    const float* v,
    const float* tau,
    const float* probs,
    const float* d_o,
    float*       dq,
    float*       dk,
    float*       dv,
    float*       dtau,
    int          B,
    int          T,
    int          H,
    int          dh,
    int          window
) {
    const int         d = H * dh;
    const std::size_t n = z(B) * z(T) * z(d);
    std::fill(dq, dq + n, 0.0F);
    std::fill(dk, dk + n, 0.0F);
    std::fill(dv, dv + n, 0.0F);
    thread_local std::vector<float> ds;
    ds.resize(z(T));
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            double dth = 0;  // a long sum of terms that mostly cancel
            for (int i = 0; i < T; ++i) {
                const std::size_t ri  = (z(b) * z(T) + z(i)) * z(d) + z(h) * z(dh);
                const float*      p   = probs + ((z(b) * z(H) + z(h)) * z(T) + z(i)) * z(T);
                const float*      doi = d_o + ri;
                // dp_ij = <do_i, v_j>; ds_ij = p_ij (dp_ij - sum_j p_ij dp_ij)
                const int lo  = window > 0 ? std::max(0, i - window + 1) : 0;
                float     pdp = 0;
                for (int j = lo; j <= i; ++j) {
                    const float* vj  = v + (z(b) * z(T) + z(j)) * z(d) + z(h) * z(dh);
                    float*       dvj = dv + (z(b) * z(T) + z(j)) * z(d) + z(h) * z(dh);
                    float        dp  = 0;
                    for (int e = 0; e < dh; ++e) {
                        dp += doi[e] * vj[e];
                        dvj[e] += p[j] * doi[e];
                    }
                    ds[z(j)] = dp;
                    pdp += p[j] * dp;
                }
                const float* qi  = q + ri;
                float*       dqi = dq + ri;
                for (int j = lo; j <= i; ++j) {
                    const std::size_t rj  = (z(b) * z(T) + z(j)) * z(d) + z(h) * z(dh);
                    const float       dsj = p[j] * (ds[z(j)] - pdp);
                    const float*      kj  = k + rj;
                    float*            dkj = dk + rj;
                    float             qk  = 0;
                    for (int e = 0; e < dh; ++e) {
                        qk += qi[e] * kj[e];
                        dqi[e] += tau[h] * dsj * kj[e];
                        dkj[e] += tau[h] * dsj * qi[e];
                    }
                    dth += static_cast<double>(dsj) * qk;
                }
            }
            dtau[h] += static_cast<float>(dth);
        }
    }
}

void attention_band_fwd(
    const float* q,
    const float* k,
    const float* v,
    const float* tau,
    float*       o,
    float*       probs,
    int          B,
    int          T,
    int          H,
    int          dh,
    int          W
) {
    const int d = H * dh;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < T; ++i) {
                const float* qi = q + (z(b) * z(T) + z(i)) * z(d) + z(h) * z(dh);
                float*       p  = probs + ((z(b) * z(H) + z(h)) * z(T) + z(i)) * z(W);
                const int    w0 = std::max(0, W - 1 - i);  // first valid band entry
                std::fill(p, p + w0, 0.0F);
                float mx = -3.4e38F;
                for (int w = w0; w < W; ++w) {
                    const int    j  = i - W + 1 + w;
                    const float* kj = k + (z(b) * z(T) + z(j)) * z(d) + z(h) * z(dh);
                    float        s  = 0;
                    for (int e = 0; e < dh; ++e) {
                        s += qi[e] * kj[e];
                    }
                    p[w] = tau[h] * s;
                    mx   = std::max(mx, p[w]);
                }
                float sum = 0;
                for (int w = w0; w < W; ++w) {
                    p[w] = std::exp(p[w] - mx);
                    sum += p[w];
                }
                const float inv = 1.0F / sum;
                float*      oi  = o + (z(b) * z(T) + z(i)) * z(d) + z(h) * z(dh);
                std::fill(oi, oi + dh, 0.0F);
                for (int w = w0; w < W; ++w) {
                    p[w] *= inv;
                    const float* vj = v + (z(b) * z(T) + z(i - W + 1 + w)) * z(d) + z(h) * z(dh);
                    for (int e = 0; e < dh; ++e) {
                        oi[e] += p[w] * vj[e];
                    }
                }
            }
        }
    }
}

void attention_band_bwd(
    const float* q,
    const float* k,
    const float* v,
    const float* tau,
    const float* probs,
    const float* d_o,
    float*       dq,
    float*       dk,
    float*       dv,
    float*       dtau,
    int          B,
    int          T,
    int          H,
    int          dh,
    int          W
) {
    const int         d = H * dh;
    const std::size_t n = z(B) * z(T) * z(d);
    std::fill(dq, dq + n, 0.0F);
    std::fill(dk, dk + n, 0.0F);
    std::fill(dv, dv + n, 0.0F);
    thread_local std::vector<float> ds;
    ds.resize(z(W));
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            double dth = 0;  // a long sum of terms that mostly cancel
            for (int i = 0; i < T; ++i) {
                const std::size_t ri  = (z(b) * z(T) + z(i)) * z(d) + z(h) * z(dh);
                const float*      p   = probs + ((z(b) * z(H) + z(h)) * z(T) + z(i)) * z(W);
                const float*      doi = d_o + ri;
                const int         w0  = std::max(0, W - 1 - i);
                float             pdp = 0;
                for (int w = w0; w < W; ++w) {
                    const std::size_t rj = (z(b) * z(T) + z(i - W + 1 + w)) * z(d) + z(h) * z(dh);
                    float             dp = 0;
                    for (int e = 0; e < dh; ++e) {
                        dp += doi[e] * v[rj + z(e)];
                        dv[rj + z(e)] += p[w] * doi[e];
                    }
                    ds[z(w)] = dp;
                    pdp += p[w] * dp;
                }
                const float* qi = q + ri;
                for (int w = w0; w < W; ++w) {
                    const std::size_t rj  = (z(b) * z(T) + z(i - W + 1 + w)) * z(d) + z(h) * z(dh);
                    const float       dsw = p[w] * (ds[z(w)] - pdp);
                    float             qk  = 0;
                    for (int e = 0; e < dh; ++e) {
                        qk += qi[e] * k[rj + z(e)];
                        dq[ri + z(e)] += tau[h] * dsw * k[rj + z(e)];
                        dk[rj + z(e)] += tau[h] * dsw * qi[e];
                    }
                    dth += static_cast<double>(dsw) * qk;
                }
            }
            dtau[h] += static_cast<float>(dth);
        }
    }
}

void mul(const float* a, const float* b, float* y, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        y[i] = a[i] * b[i];
    }
}

void rglru_fwd(
    const float* v,
    const float* r,
    const float* nu,
    const float* h0,
    float*       h,
    float*       last,
    int          B,
    int          T,
    int          d,
    float        c
) {
    for (int ch = 0; ch < d; ++ch) {
        const float k = c * std::exp(nu[ch]);
        for (int b = 0; b < B; ++b) {
            float s = h0[z(b) * z(d) + z(ch)];
            for (int t = 0; t < T; ++t) {
                const std::size_t i = (z(b) * z(T) + z(t)) * z(d) + z(ch);
                const float       a = std::exp(-k * r[i]);
                s                   = (a * s) + (std::sqrt(std::max(1.0F - (a * a), 0.0F)) * v[i]);
                h[i]                = s;
            }
            last[z(b) * z(d) + z(ch)] = s;
        }
    }
}

void rglru_bwd(
    const float* v,
    const float* r,
    const float* nu,
    const float* h0,
    const float* h,
    const float* dh,
    float*       dv,
    float*       dr,
    float*       dnu,
    int          B,
    int          T,
    int          d,
    float        c
) {
    // g_t = dh_t + a_{t+1} g_{t+1};  dv = beta g;  da = g (h_{t-1} - (a / beta) v);
    // a = exp(-k r), k = c exp(nu): dr = -k a da;  dnu = sum -k r a da.
    for (int ch = 0; ch < d; ++ch) {
        const float k   = c * std::exp(nu[ch]);
        double      dnk = 0;
        for (int b = 0; b < B; ++b) {
            float g      = 0;
            float a_next = 0;
            for (int t = T - 1; t >= 0; --t) {
                const std::size_t i    = (z(b) * z(T) + z(t)) * z(d) + z(ch);
                const float       a    = std::exp(-k * r[i]);
                const float       beta = std::sqrt(std::max(1.0F - (a * a), 1e-12F));
                g                      = dh[i] + (a_next * g);
                a_next                 = a;
                dv[i]                  = beta * g;
                const float prev       = t > 0 ? h[i - z(d)] : h0[z(b) * z(d) + z(ch)];
                const float da         = g * (prev - ((a / beta) * v[i]));
                dr[i]                  = -k * a * da;
                dnk += static_cast<double>(-k * r[i] * a * da);
            }
        }
        dnu[ch] += static_cast<float>(dnk);
    }
}

namespace {
float logistic(float x) {
    return 1.0F / (1.0F + std::exp(-x));
}
}  // namespace

namespace {
using Complex = std::complex<float>;

struct Pairs {  // [w real parts | w imaginary parts] per row
    const float* x;
    int          w;
    Complex      operator()(std::size_t row, int ch) const {
        const std::size_t at = (row * 2 * z(w)) + z(ch);
        return {x[at], x[at + z(w)]};
    }
};
void put(float* x, int w, std::size_t row, int ch, Complex v) {
    const std::size_t at = (row * 2 * z(w)) + z(ch);
    x[at]                = v.real();
    x[at + z(w)]         = v.imag();
}
Complex each(Complex a, Complex b) {  // real by real, imaginary by imaginary
    return {a.real() * b.real(), a.imag() * b.imag()};
}
Complex logistic(Complex x) {
    return {logistic(x.real()), logistic(x.imag())};
}
Complex slope(Complex g) {  // of the logistic, from its value
    return {g.real() * (1.0F - g.real()), g.imag() * (1.0F - g.imag())};
}

void gated_clru_fwd(const GatedLruArgs& x, float* h, float* last, float* out) {
    const int   w = x.d;
    const Pairs u{x.u, w}, i{x.i, w}, o{x.o, w}, bi{x.bi, w}, bo{x.bo, w}, h0{x.h0, w};
    for (int b = 0; b < x.B; ++b) {
        for (int ch = 0; ch < w; ++ch) {
            const Complex rate{-std::exp(x.nu[ch]), x.theta[ch]};  // log lambda
            Complex       s = h0(z(b), ch);
            for (int t = 0; t < x.T; ++t) {
                const std::size_t row   = (z(b) * z(x.T)) + z(t);
                const float       clock = x.c * logistic(x.r[(row * z(w)) + z(ch)] + x.br[ch]);
                const float       in    = std::sqrt(-std::expm1(2.0F * clock * rate.real()));
                s                       = (std::exp(clock * rate) * s)
                    + (in * each(logistic(i(row, ch) + bi(0, ch)), u(row, ch)));
                put(h, w, row, ch, s);
                put(out, w, row, ch, each(logistic(o(row, ch) + bo(0, ch)), s));
            }
            put(last, w, z(b), ch, s);
        }
    }
}

void gated_clru_bwd(
    const GatedLruArgs& x, const float* h, const float* dz, const GatedLruGradArgs& grad
) {
    const int   w = x.d;
    const Pairs u{x.u, w}, i{x.i, w}, o{x.o, w}, bi{x.bi, w}, bo{x.bo, w}, h0{x.h0, w}, hs{h, w},
        dy{dz, w};
    for (int ch = 0; ch < w; ++ch) {
        const Complex        rate{-std::exp(x.nu[ch]), x.theta[ch]};
        std::complex<double> sum_i, sum_o, sum_rate;
        double               sum_r = 0;
        for (int b = 0; b < x.B; ++b) {
            Complex g, a_next;
            for (int t = x.T - 1; t >= 0; --t) {
                const std::size_t row = (z(b) * z(x.T)) + z(t);
                const Complex     gi = logistic(i(row, ch) + bi(0, ch)), ut = u(row, ch);
                const Complex     go = logistic(o(row, ch) + bo(0, ch)), y = dy(row, ch);
                const float       gr    = logistic(x.r[(row * z(w)) + z(ch)] + x.br[ch]);
                const float       clock = x.c * gr;
                const Complex     a     = std::exp(clock * rate);
                const float       in =
                    std::sqrt(std::max(-std::expm1(2.0F * clock * rate.real()), 1e-12F));
                g      = each(go, y) + (std::conj(a_next) * g);
                a_next = a;
                // dL = Re(conj(g) dh): through a = exp(clock rate) and through `in`
                const Complex prev  = t > 0 ? hs(row - 1, ch) : h0(z(b), ch);
                const Complex back  = std::conj(g) * prev * a;
                const Complex v     = each(gi, ut);
                const float   along = (g.real() * v.real()) + (g.imag() * v.imag());
                const Complex drate{back.real() - (along * std::norm(a) / in), -back.imag()};
                const float   dclock = (drate.real() * rate.real()) + (drate.imag() * rate.imag());
                const Complex di     = each(each(in * g, ut), slope(gi));
                const Complex d_o    = each(each(y, hs(row, ch)), slope(go));
                const float   dr     = x.c * dclock * gr * (1.0F - gr);
                put(grad.u, w, row, ch, each(in * g, gi));
                put(grad.i, w, row, ch, di);
                put(grad.o, w, row, ch, d_o);
                grad.r[(row * z(w)) + z(ch)] = dr;
                sum_rate += clock * drate;
                sum_i += di;
                sum_o += d_o;
                sum_r += static_cast<double>(dr);
            }
        }
        grad.nu[ch] += static_cast<float>(sum_rate.real()) * rate.real();
        grad.theta[ch] += static_cast<float>(sum_rate.imag());
        grad.br[ch] += static_cast<float>(sum_r);
        grad.bi[ch] += static_cast<float>(sum_i.real());
        grad.bi[w + ch] += static_cast<float>(sum_i.imag());
        grad.bo[ch] += static_cast<float>(sum_o.real());
        grad.bo[w + ch] += static_cast<float>(sum_o.imag());
    }
}
}  // namespace

void gated_lru_fwd(const GatedLruArgs& x, float* h, float* last, float* out) {
    if (x.theta != nullptr) {
        gated_clru_fwd(x, h, last, out);
        return;
    }
    for (int b = 0; b < x.B; ++b) {
        for (int ch = 0; ch < x.d; ++ch) {
            const float k = x.c * std::exp(x.nu[ch]);
            float       s = x.h0[z(b) * z(x.d) + z(ch)];
            for (int t = 0; t < x.T; ++t) {
                const std::size_t at = (z(b) * z(x.T) + z(t)) * z(x.d) + z(ch);
                const float       a  = std::exp(-k * logistic(x.r[at] + x.br[ch]));
                const float       v  = logistic(x.i[at] + x.bi[ch]) * x.u[at];
                s                    = (a * s) + (std::sqrt(std::max(1.0F - (a * a), 0.0F)) * v);
                h[at]                = s;
                out[at]              = logistic(x.o[at] + x.bo[ch]) * s;
            }
            last[z(b) * z(x.d) + z(ch)] = s;
        }
    }
}

void gated_lru_bwd(
    const GatedLruArgs& x, const float* h, const float* dz, const GatedLruGradArgs& grad
) {
    if (x.theta != nullptr) {
        gated_clru_bwd(x, h, dz, grad);
        return;
    }
    // g = dL/dh_t = go dz + a_{t+1} g_{t+1}, then as in rglru_bwd with v = gi u
    for (int ch = 0; ch < x.d; ++ch) {
        const float k   = x.c * std::exp(x.nu[ch]);
        double      dnu = 0, dbi = 0, dbr = 0, dbo = 0;
        for (int b = 0; b < x.B; ++b) {
            float g      = 0;
            float a_next = 0;
            for (int t = x.T - 1; t >= 0; --t) {
                const std::size_t at   = (z(b) * z(x.T) + z(t)) * z(x.d) + z(ch);
                const float       gi   = logistic(x.i[at] + x.bi[ch]);
                const float       gr   = logistic(x.r[at] + x.br[ch]);
                const float       go   = logistic(x.o[at] + x.bo[ch]);
                const float       y    = dz[at];
                const float       u    = x.u[at];
                const float       a    = std::exp(-k * gr);
                const float       beta = std::sqrt(std::max(1.0F - (a * a), 1e-12F));
                g                      = (go * y) + (a_next * g);
                a_next                 = a;
                const float prev       = t > 0 ? h[at - z(x.d)] : x.h0[z(b) * z(x.d) + z(ch)];
                const float da         = g * (prev - ((a / beta) * gi * u));
                const float dv         = beta * g;
                const float di         = dv * u * gi * (1.0F - gi);
                const float dr         = -k * a * da * gr * (1.0F - gr);
                const float d_o        = y * h[at] * go * (1.0F - go);
                grad.u[at]             = dv * gi;
                grad.i[at]             = di;
                grad.r[at]             = dr;
                grad.o[at]             = d_o;
                dnu += static_cast<double>(-k * gr * a * da);
                dbi += static_cast<double>(di);
                dbr += static_cast<double>(dr);
                dbo += static_cast<double>(d_o);
            }
        }
        grad.nu[ch] += static_cast<float>(dnu);
        grad.bi[ch] += static_cast<float>(dbi);
        grad.br[ch] += static_cast<float>(dbr);
        grad.bo[ch] += static_cast<float>(dbo);
    }
}

void lru_fwd(
    const float* x, const float* nu, const float* h0, float* h, float* last, int B, int T, int d
) {
    for (int c = 0; c < d; ++c) {
        const float lam = std::exp(-std::exp(nu[c]));
        const float gam = std::sqrt(std::max(1.0F - (lam * lam), 0.0F));
        for (int b = 0; b < B; ++b) {
            float s = h0[z(b) * z(d) + z(c)];
            for (int t = 0; t < T; ++t) {
                const std::size_t r = (z(b) * z(T) + z(t)) * z(d) + z(c);
                s                   = (lam * s) + (gam * x[r]);
                h[r]                = s;
            }
            last[z(b) * z(d) + z(c)] = s;
        }
    }
}

void lru_bwd(
    const float* x,
    const float* nu,
    const float* h0,
    const float* h,
    const float* dh,
    float*       dx,
    float*       dnu,
    int          B,
    int          T,
    int          d
) {
    // g_t = dh_t + lambda g_{t+1};  dx_t = gamma g_t;
    // dlambda = sum_t g_t (h_{t-1} - (lambda / gamma) x_t);  dnu = dlambda * lambda ln(lambda).
    for (int c = 0; c < d; ++c) {
        const float lam  = std::exp(-std::exp(nu[c]));
        const float gam  = std::sqrt(std::max(1.0F - (lam * lam), 1e-12F));
        const float dgam = -lam / gam;
        double      dlam = 0;
        for (int b = 0; b < B; ++b) {
            float g = 0;
            for (int t = T - 1; t >= 0; --t) {
                const std::size_t r = (z(b) * z(T) + z(t)) * z(d) + z(c);
                g                   = dh[r] + (lam * g);
                dx[r]               = gam * g;
                const float prev    = t > 0 ? h[r - z(d)] : h0[z(b) * z(d) + z(c)];
                dlam += static_cast<double>(g * (prev + (dgam * x[r])));
            }
        }
        dnu[c] += static_cast<float>(dlam) * lam * std::log(lam);
    }
}

void clru_fwd(
    const float* x,
    const float* nu,
    const float* theta,
    const float* h0,
    float*       h,
    float*       last,
    int          B,
    int          T,
    int          w
) {
    const Pairs xs{x, w}, start{h0, w};
    for (int ch = 0; ch < w; ++ch) {
        const float   s   = -std::exp(nu[ch]);
        const Complex lam = std::polar(std::exp(s), theta[ch]);
        const float   in  = std::sqrt(-std::expm1(2.0F * s));
        for (int b = 0; b < B; ++b) {
            Complex state = start(z(b), ch);
            for (int t = 0; t < T; ++t) {
                const std::size_t row = (z(b) * z(T)) + z(t);
                state                 = (lam * state) + (in * xs(row, ch));
                put(h, w, row, ch, state);
            }
            put(last, w, z(b), ch, state);
        }
    }
}

void clru_bwd(
    const float* x,
    const float* nu,
    const float* theta,
    const float* h0,
    const float* h,
    const float* dh,
    float*       dx,
    float*       dnu,
    float*       dtheta,
    int          B,
    int          T,
    int          w
) {
    const Pairs xs{x, w}, start{h0, w}, hs{h, w}, dhs{dh, w};
    for (int ch = 0; ch < w; ++ch) {
        const float          s   = -std::exp(nu[ch]);
        const Complex        lam = std::polar(std::exp(s), theta[ch]);
        const float          in  = std::sqrt(std::max(-std::expm1(2.0F * s), 1e-12F));
        std::complex<double> back;       // sum conj(g) h_{t-1}
        double               along = 0;  // sum Re(conj(g) x)
        for (int b = 0; b < B; ++b) {
            Complex g;
            for (int t = T - 1; t >= 0; --t) {
                const std::size_t row = (z(b) * z(T)) + z(t);
                const Complex     xt  = xs(row, ch);
                g                     = dhs(row, ch) + (std::conj(lam) * g);
                back += std::conj(g) * (t > 0 ? hs(row - 1, ch) : start(z(b), ch));
                along += static_cast<double>((g.real() * xt.real()) + (g.imag() * xt.imag()));
                put(dx, w, row, ch, in * g);
            }
        }
        const std::complex<double> turned = back * std::complex<double>(lam);
        const double ds = turned.real() - (along * static_cast<double>(std::norm(lam) / in));
        dnu[ch] += static_cast<float>(ds) * s;
        dtheta[ch] -= static_cast<float>(turned.imag());
    }
}

void embedding_fwd(
    const std::int32_t* ids, const float* w, float* y, std::int64_t n, int d, int vocab
) {
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int32_t id = ids[i];
        if (id < 0 || id >= vocab) {
            std::fill(y + z(i) * z(d), y + z(i + 1) * z(d), 0.0F);  // checked in ops
            continue;
        }
        std::memcpy(y + z(i) * z(d), w + z(id) * z(d), z(d) * sizeof(float));
    }
}

void embedding_bwd(const std::int32_t* ids, const float* dy, float* dw, std::int64_t n, int d) {
    for (std::int64_t i = 0; i < n; ++i) {
        float*       row = dw + z(ids[i]) * z(d);
        const float* g   = dy + z(i) * z(d);
        for (int j = 0; j < d; ++j) {
            row[j] += g[j];
        }
    }
}

double softmax_xent(
    const float*        logits,
    const std::int32_t* target,
    const float*        mask,
    float*              dlogits,
    std::int64_t        m,
    int                 V,
    float               weight
) {
    double count = 0;
    for (std::int64_t r = 0; r < m; ++r) {
        count += (mask == nullptr || mask[r] != 0.0F) ? 1.0 : 0.0;
    }
    const float scale = count > 0 ? weight / static_cast<float>(count) : 0.0F;
    double      loss  = 0;
    for (std::int64_t r = 0; r < m; ++r) {
        const float* x  = logits + z(r) * z(V);
        float*       dx = dlogits + z(r) * z(V);
        if (mask != nullptr && mask[r] == 0.0F) {
            std::fill(dx, dx + V, 0.0F);
            continue;
        }
        float mx = -3.4e38F;
        for (int j = 0; j < V; ++j) {
            mx = std::max(mx, x[j]);
        }
        const std::int32_t t     = target[r];
        const float        right = x[t];  // before the loop: dlogits may be the logits themselves
        float              sum   = 0;
        for (int j = 0; j < V; ++j) {
            dx[j] = std::exp(x[j] - mx);
            sum += dx[j];
        }
        loss += static_cast<double>(std::log(sum) + mx - right);
        const float inv = scale / sum;
        for (int j = 0; j < V; ++j) {
            dx[j] *= inv;
        }
        dx[t] -= scale;
    }
    return count > 0 ? loss / count : 0.0;
}

void weighted_xent(
    const float*        logits,
    const std::int32_t* target,
    const float*        weight,
    float*              nll,
    float*              dlogits,
    std::int64_t        m,
    int                 V
) {
    for (std::int64_t r = 0; r < m; ++r) {
        const float* x     = logits + z(r) * z(V);
        const float  mx    = *std::max_element(x, x + V);
        const auto   t     = static_cast<std::size_t>(target[r]);
        const float  right = x[t];  // before the gradient: dlogits may be the logits themselves
        float        sum   = 0;
        for (int j = 0; j < V; ++j) {
            sum += std::exp(x[j] - mx);
        }
        nll[r] = std::log(sum) + mx - right;
        if (dlogits != nullptr) {
            float*      dx = dlogits + z(r) * z(V);
            const float k  = weight[r] / sum;
            for (int j = 0; j < V; ++j) {
                dx[j] = k * std::exp(x[j] - mx);
            }
            dx[t] -= weight[r];
        }
    }
}

double sequence_accuracy(
    const float* logits, const std::int32_t* target, const float* mask, int B, int T, int V
) {
    double hit = 0, count = 0;
    for (int b = 0; b < B; ++b) {
        bool any = false, ok = true;
        for (int t = 0; t < T; ++t) {
            const std::size_t r = z(b) * z(T) + z(t);
            if (mask != nullptr && mask[r] == 0.0F) {
                continue;
            }
            any            = true;
            const float* x = logits + r * z(V);
            ok             = ok && (std::max_element(x, x + V) - x) == target[r];
        }
        hit += any && ok ? 1.0 : 0.0;
        count += any ? 1.0 : 0.0;
    }
    return count > 0 ? hit / count : 0.0;
}

double token_accuracy(
    const float* logits, const std::int32_t* target, const float* mask, std::int64_t m, int V
) {
    double hit = 0, count = 0;
    for (std::int64_t r = 0; r < m; ++r) {
        if (mask != nullptr && mask[r] == 0.0F) {
            continue;
        }
        const float* x = logits + z(r) * z(V);
        hit += (std::max_element(x, x + V) - x) == target[r] ? 1.0 : 0.0;
        count += 1.0;
    }
    return count > 0 ? hit / count : 0.0;
}

// ---- Euclidean building blocks ---------------------------------------------------------------

void rmsnorm_fwd(const float* x, const float* w, float* y, float* inv, int m, int n, float eps) {
    for (int i = 0; i < m; ++i) {
        const float* rx = x + z(i) * z(n);
        float*       ry = y + z(i) * z(n);
        double       ss = 0;
        for (int j = 0; j < n; ++j) {
            ss += static_cast<double>(rx[j]) * rx[j];
        }
        const float q = 1.0F / std::sqrt(static_cast<float>(ss / n) + eps);
        inv[i]        = q;
        for (int j = 0; j < n; ++j) {
            ry[j] = rx[j] * q * w[j];
        }
    }
}

void rmsnorm_bwd(
    const float* x,
    const float* w,
    const float* inv,
    const float* dy,
    float*       dx,
    float*       dw,
    int          m,
    int          n
) {
    // y = x q w:  dx = q (w dy - x q^2 mean(w dy x)),  dw += dy x q
    for (int i = 0; i < m; ++i) {
        const float* rx  = x + z(i) * z(n);
        const float* rdy = dy + z(i) * z(n);
        float*       rdx = dx + z(i) * z(n);
        const float  q   = inv[i];
        float        s   = 0;
        for (int j = 0; j < n; ++j) {
            s += w[j] * rdy[j] * rx[j];
            dw[j] += rdy[j] * rx[j] * q;
        }
        const float k = q * q * s / static_cast<float>(n);
        for (int j = 0; j < n; ++j) {
            rdx[j] = q * ((w[j] * rdy[j]) - (rx[j] * k));
        }
    }
}

void swiglu_fwd(const float* zz, float* y, int m, int f) {
    for (int i = 0; i < m; ++i) {
        const float* g = zz + z(i) * z(2 * f);
        const float* u = g + f;
        float*       o = y + z(i) * z(f);
        for (int j = 0; j < f; ++j) {
            const float sg = 1.0F / (1.0F + std::exp(-g[j]));
            o[j]           = g[j] * sg * u[j];
        }
    }
}

void swiglu_bwd(const float* zz, const float* dy, float* dz, int m, int f) {
    for (int i = 0; i < m; ++i) {
        const float* g  = zz + z(i) * z(2 * f);
        const float* u  = g + f;
        const float* d  = dy + z(i) * z(f);
        float*       dg = dz + z(i) * z(2 * f);
        float*       du = dg + f;
        for (int j = 0; j < f; ++j) {  // both read first: dz may be z
            const float gj = g[j], uj = u[j];
            const float sg = 1.0F / (1.0F + std::exp(-gj));
            du[j]          = d[j] * gj * sg;
            dg[j]          = d[j] * uj * sg * (1.0F + (gj * (1.0F - sg)));
        }
    }
}

void pair_mul_fwd(const float* x, const float* g, float* y, int m, int w) {
    for (int i = 0; i < m; ++i) {
        const float* rx = x + z(i) * z(2 * w);
        const float* rg = g + z(i) * z(w);
        float*       ry = y + z(i) * z(2 * w);
        for (int k = 0; k < w; ++k) {
            ry[k]     = rx[k] * rg[k];
            ry[k + w] = rx[k + w] * rg[k];
        }
    }
}

void pair_mul_bwd(
    const float* x, const float* g, const float* dy, float* dx, float* dg, int m, int w
) {
    for (int i = 0; i < m; ++i) {
        const float* rx  = x + z(i) * z(2 * w);
        const float* rg  = g + z(i) * z(w);
        const float* rdy = dy + z(i) * z(2 * w);
        float*       rdx = dx + z(i) * z(2 * w);
        float*       rdg = dg + z(i) * z(w);
        for (int k = 0; k < w; ++k) {
            rdg[k]     = (rdy[k] * rx[k]) + (rdy[k + w] * rx[k + w]);
            rdx[k]     = rdy[k] * rg[k];
            rdx[k + w] = rdy[k + w] * rg[k];
        }
    }
}

void muon_momentum(
    const float* g, float* m, float* u, float* part, int rows, int cols, bool trans, float beta
) {
    const std::int64_t n = std::int64_t{rows} * cols;
    for (std::int64_t k = 0; k * 256 < n; ++k) {
        double s = 0;
        for (std::int64_t i = k * 256; i < std::min(n, (k + 1) * 256); ++i) {
            m[i]                                            = (beta * m[i]) + g[i];
            const float uv                                  = g[i] + (beta * m[i]);
            u[trans ? ((i % cols) * rows) + (i / cols) : i] = uv;
            s += static_cast<double>(uv) * uv;
        }
        part[k] = static_cast<float>(s);
    }
}

void muon_normalize(float* x, const float* part, std::int64_t nparts, std::int64_t n, float eps) {
    double s = 0;
    for (std::int64_t k = 0; k < nparts; ++k) {
        s += part[k];
    }
    const auto r = static_cast<float>(1.0 / std::sqrt(s + eps));
    for (std::int64_t i = 0; i < n; ++i) {
        x[i] *= r;
    }
}

void lincomb(const float* x, const float* y, float* out, std::int64_t n, float a, float b) {
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = (a * x[i]) + (b * y[i]);
    }
}

void muon_update(
    float* w, float* g, const float* o, int rows, int cols, bool trans, float lr, float keep
) {
    const std::int64_t n = std::int64_t{rows} * cols;
    for (std::int64_t i = 0; i < n; ++i) {
        const float ov = o[trans ? ((i % cols) * rows) + (i / cols) : i];
        w[i]           = (keep * w[i]) - (lr * ov);
        g[i]           = 0;
    }
}

void gemm_batched(const GemmProblem* p, int count) {
    for (int q = 0; q < count; ++q) {
        const GemmProblem& t = p[q];
        for (int i = 0; i < t.m; ++i) {
            for (int j = 0; j < t.n; ++j) {
                float acc = 0;
                for (int k = 0; k < t.k; ++k) {
                    acc += t.a[(i * t.ars) + (k * t.acs)] * t.b[(k * t.brs) + (j * t.bcs)];
                }
                float v = t.beta * acc;
                if (t.alpha != 0.0F) {
                    v += t.alpha * t.e[(i * t.crs) + j];
                }
                t.c[(i * t.crs) + j] = v;
            }
        }
    }
}

void cglru_fwd(const float* p, const float* h0, float* h, float* last, int B, int T, int w) {
    const int W2 = 2 * w, W4 = 4 * w;
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < w; ++k) {
            float hr = h0[z(b) * z(W2) + z(k)];
            float hi = h0[z(b) * z(W2) + z(w + k)];
            for (int t = 0; t < T; ++t) {
                const std::size_t row = z(b) * z(T) + z(t);
                const float*      pr  = p + row * z(W4);
                const float       g   = 1.0F / (1.0F + std::exp(-pr[k]));
                const float       c = std::cos(pr[w + k]), s = std::sin(pr[w + k]);
                const float       nr = (g * ((c * hr) - (s * hi))) + ((1.0F - g) * pr[(2 * w) + k]);
                const float       ni = (g * ((c * hi) + (s * hr))) + ((1.0F - g) * pr[(3 * w) + k]);
                hr                   = nr;
                hi                   = ni;
                h[row * z(W2) + z(k)]     = hr;
                h[row * z(W2) + z(w + k)] = hi;
            }
            last[z(b) * z(W2) + z(k)]     = hr;
            last[z(b) * z(W2) + z(w + k)] = hi;
        }
    }
}

void cglru_bwd(
    const float* p, const float* h0, const float* h, const float* dh, float* dp, int B, int T, int w
) {
    // A = g e^(i theta).  G_t = dh_t + conj(A_{t+1}) G_{t+1};  du = (1 - g) G;
    // (dAr, dAi) = G conj(h_{t-1});  dg = dAr cos + dAi sin - Re(G conj(u));
    // dtheta = g (dAi cos - dAr sin);  da = dg g (1 - g).
    const int W2 = 2 * w, W4 = 4 * w;
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < w; ++k) {
            float gr = 0, gi = 0, nar = 0, nai = 0;  // G and A_{t+1}
            for (int t = T - 1; t >= 0; --t) {
                const std::size_t row = z(b) * z(T) + z(t);
                const float*      pr  = p + row * z(W4);
                float*            dpr = dp + row * z(W4);
                const std::size_t ir = row * z(W2) + z(k), ii = ir + z(w);
                const float       ngr = dh[ir] + (nar * gr) + (nai * gi);
                const float       ngi = dh[ii] + (nar * gi) - (nai * gr);
                gr                    = ngr;
                gi                    = ngi;
                const float g         = 1.0F / (1.0F + std::exp(-pr[k]));
                const float c = std::cos(pr[w + k]), s = std::sin(pr[w + k]);
                nar            = g * c;
                nai            = g * s;
                const float ur = pr[(2 * w) + k], ui = pr[(3 * w) + k];
                const float hr  = t > 0 ? h[ir - z(W2)] : h0[z(b) * z(W2) + z(k)];
                const float hi  = t > 0 ? h[ii - z(W2)] : h0[z(b) * z(W2) + z(w + k)];
                const float dar = (gr * hr) + (gi * hi), dai = (gi * hr) - (gr * hi);
                const float dg   = (dar * c) + (dai * s) - ((gr * ur) + (gi * ui));
                dpr[k]           = dg * g * (1.0F - g);
                dpr[w + k]       = g * ((dai * c) - (dar * s));
                dpr[(2 * w) + k] = (1.0F - g) * gr;
                dpr[(3 * w) + k] = (1.0F - g) * gi;
            }
        }
    }
}

void concat_cols(const float* a, const float* b, float* y, int m, int na, int nb) {
    for (int i = 0; i < m; ++i) {
        std::copy_n(a + z(i) * z(na), na, y + z(i) * z(na + nb));
        std::copy_n(b + z(i) * z(nb), nb, y + z(i) * z(na + nb) + na);
    }
}

void split_cols(const float* y, float* a, float* b, int m, int na, int nb) {
    for (int i = 0; i < m; ++i) {
        std::copy_n(y + z(i) * z(na + nb), na, a + z(i) * z(na));
        std::copy_n(y + z(i) * z(na + nb) + na, nb, b + z(i) * z(nb));
    }
}

void rope(
    const float* x, float* y, int rows, int T, int H, int dh, float theta, float sign, int offset
) {
    const int half = dh / 2;
    for (int r = 0; r < rows; ++r) {
        const float pos = static_cast<float>(offset + (r % T));
        for (int h = 0; h < H; ++h) {
            const std::size_t base = (z(r) * z(H) + z(h)) * z(dh);
            for (int e = 0; e < half; ++e) {
                const float freq =
                    std::pow(theta, -2.0F * static_cast<float>(e) / static_cast<float>(dh));
                const float a = pos * freq, c = std::cos(a), s = sign * std::sin(a);
                const float x0 = x[base + z(e)], x1 = x[base + z(e + half)];
                y[base + z(e)]        = (x0 * c) - (x1 * s);
                y[base + z(e + half)] = (x0 * s) + (x1 * c);
            }
        }
    }
}

void cache_write(const float* x, float* cache, int B, int Tmax, int d, int t) {
    for (int b = 0; b < B; ++b) {
        std::copy(
            x + (z(b) * z(d)), x + (z(b + 1) * z(d)), cache + ((z(b) * z(Tmax) + z(t)) * z(d))
        );
    }
}

void attend_one(
    const float* q,
    const float* kc,
    const float* vc,
    const float* scale,
    float*       o,
    int          B,
    int          Tmax,
    int          H,
    int          dh,
    int          t,
    int          window
) {
    const int          d  = H * dh;
    const int          lo = window > 0 ? std::max(0, t - window + 1) : 0;
    std::vector<float> p(static_cast<std::size_t>(t - lo + 1));
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const float* qi = q + (z(b) * z(d)) + (z(h) * z(dh));
            float        mx = -3.4e38F;
            for (int j = lo; j <= t; ++j) {
                const float* kj = kc + ((z(b) * z(Tmax) + z(j)) * z(d)) + (z(h) * z(dh));
                float        s  = 0;
                for (int e = 0; e < dh; ++e) {
                    s += qi[e] * kj[e];
                }
                p[z(j - lo)] = scale[h] * s;
                mx           = std::max(mx, p[z(j - lo)]);
            }
            float sum = 0;
            for (float& v : p) {
                v = std::exp(v - mx);
                sum += v;
            }
            float* oi = o + (z(b) * z(d)) + (z(h) * z(dh));
            std::fill(oi, oi + dh, 0.0F);
            for (int j = lo; j <= t; ++j) {
                const float* vj = vc + ((z(b) * z(Tmax) + z(j)) * z(d)) + (z(h) * z(dh));
                const float  w  = p[z(j - lo)] / sum;
                for (int e = 0; e < dh; ++e) {
                    oi[e] += w * vj[e];
                }
            }
        }
    }
}

void scale_rows(const float* x, const float* g, float* y, int m, int n, bool accumulate) {
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            const std::size_t i = (z(r) * z(n)) + z(c);
            y[i]                = (accumulate ? y[i] : 0.0F) + (g[r] * x[i]);
        }
    }
}

void row_dots(const float* a, const float* b, float* out, int m, int n) {
    for (int r = 0; r < m; ++r) {
        float s = 0;
        for (int c = 0; c < n; ++c) {
            s += a[(z(r) * z(n)) + z(c)] * b[(z(r) * z(n)) + z(c)];
        }
        out[r] = s;
    }
}

void gelu_fwd(const float* x, float* y, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        y[i] = 0.5F * x[i] * (1.0F + std::erf(x[i] * 0.70710678F));
    }
}

void gelu_bwd(const float* x, const float* dy, float* dx, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        const float cdf = 0.5F * (1.0F + std::erf(x[i] * 0.70710678F));
        const float pdf = 0.39894228F * std::exp(-0.5F * x[i] * x[i]);
        dx[i]           = dy[i] * (cdf + (x[i] * pdf));
    }
}

void crglru_fwd(
    const float* v,
    const float* r,
    const float* nu,
    const float* theta,
    const float* h0,
    float*       h,
    float*       last,
    int          B,
    int          T,
    int          w,
    float        c
) {
    const int W2 = 2 * w;
    for (int ch = 0; ch < w; ++ch) {
        const float sr = -std::exp(nu[ch]);
        const float th = theta[ch];
        for (int b = 0; b < B; ++b) {
            float hr = h0[z(b) * z(W2) + z(ch)];
            float hi = h0[z(b) * z(W2) + z(w + ch)];
            for (int t = 0; t < T; ++t) {
                const std::size_t row = (z(b) * z(T) + z(t));
                const float       al  = c * r[row * z(w) + z(ch)];
                const float       mg  = std::exp(al * sr);
                const float       ar  = mg * std::cos(al * th);
                const float       ai  = mg * std::sin(al * th);
                const float       n   = std::sqrt(std::max(-std::expm1(2.0F * al * sr), 0.0F));
                const std::size_t ir  = row * z(W2) + z(ch);
                const std::size_t ii  = ir + z(w);
                const float       nr  = (ar * hr) - (ai * hi) + (n * v[ir]);
                const float       ni  = (ar * hi) + (ai * hr) + (n * v[ii]);
                hr                    = nr;
                hi                    = ni;
                h[ir]                 = hr;
                h[ii]                 = hi;
            }
            last[z(b) * z(W2) + z(ch)]     = hr;
            last[z(b) * z(W2) + z(w + ch)] = hi;
        }
    }
}

void crglru_bwd(
    const float* v,
    const float* r,
    const float* nu,
    const float* theta,
    const float* h0,
    const float* h,
    const float* dh,
    float*       dv,
    float*       dr,
    float*       dnu,
    float*       dtheta,
    int          B,
    int          T,
    int          w,
    float        c
) {
    // G_t = dh_t + conj(a_{t+1}) G_{t+1};  dv = n G;  (A, B) = G conj(h_{t-1}) = dL/d(Re a, Im a);
    // dn = Re(G conj(v)).  a = exp(al (s + i th)), n = sqrt(1 - m^2), m = exp(al s):
    //   d/dal: A (s ar - th ai) + B (s ai + th ar) - dn s m^2 / n
    //   d/ds:  al (A ar + B ai) - dn al m^2 / n      (s = -exp(nu): dnu = s d/ds)
    //   d/dth: al (B ar - A ai)
    const int W2 = 2 * w;
    for (int ch = 0; ch < w; ++ch) {
        const float sr = -std::exp(nu[ch]);
        const float th = theta[ch];
        double      ds = 0, dth = 0;
        for (int b = 0; b < B; ++b) {
            float gr = 0, gi = 0, nar = 0, nai = 0;  // G and a_{t+1}
            for (int t = T - 1; t >= 0; --t) {
                const std::size_t row = (z(b) * z(T) + z(t));
                const std::size_t ir  = row * z(W2) + z(ch);
                const std::size_t ii  = ir + z(w);
                const float       ngr = dh[ir] + (nar * gr) + (nai * gi);
                const float       ngi = dh[ii] + (nar * gi) - (nai * gr);
                gr                    = ngr;
                gi                    = ngi;
                const float al        = c * r[row * z(w) + z(ch)];
                const float mg        = std::exp(al * sr);
                const float ar        = mg * std::cos(al * th);
                const float ai        = mg * std::sin(al * th);
                const float n         = std::sqrt(std::max(-std::expm1(2.0F * al * sr), 1e-12F));
                nar                   = ar;
                nai                   = ai;
                dv[ir]                = n * gr;
                dv[ii]                = n * gi;
                const float pr        = t > 0 ? h[ir - z(W2)] : h0[z(b) * z(W2) + z(ch)];
                const float pi        = t > 0 ? h[ii - z(W2)] : h0[z(b) * z(W2) + z(w + ch)];
                const float A         = (gr * pr) + (gi * pi);
                const float Bq        = (gi * pr) - (gr * pi);
                const float dn        = (gr * v[ir]) + (gi * v[ii]);
                const float mn        = mg * mg / n;
                const float dal =
                    (A * ((sr * ar) - (th * ai))) + (Bq * ((sr * ai) + (th * ar))) - (dn * sr * mn);
                dr[row * z(w) + z(ch)] = c * dal;
                ds += static_cast<double>(al * ((A * ar) + (Bq * ai) - (dn * mn)));
                dth += static_cast<double>(al * ((Bq * ar) - (A * ai)));
            }
        }
        dnu[ch] += static_cast<float>(ds * sr);
        dtheta[ch] += static_cast<float>(dth);
    }
}

}  // namespace ml::cpu
