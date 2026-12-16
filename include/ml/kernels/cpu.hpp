#pragma once
// CPU kernels on raw pointers: the explicit, zero-overhead layer. Layers reach them through
// ml::ops (shape checks + device dispatch); hot paths may call them directly.
//
// Conventions: row-major, contiguous rows. "acc" = add into the output instead of
// overwriting. Functions documented with "+=" always accumulate (gradients).

#include <cstdint>

namespace ml::cpu {

// C[m, n] (+)= op(A) op(B), op(A) [m, k], op(B) [k, n]. A stored [m, k] or, if ta, [k, m];
// B stored [k, n] or, if tb, [n, k]. Transposes are free: backward needs no copies.
void gemm(
    const float* a, const float* b, float* c, int m, int n, int k, bool ta, bool tb, bool acc
);

void add_row_vector(float* y, const float* v, int m, int n);              // y[i, :] += v
void mul_row_vector(float* y, const float* v, int m, int n);              // y[i, :] *= v
void col_dots(const float* a, const float* b, float* out, int m, int n);  // out += sum_i a[i] b[i]

// Rows to unit L2 norm: y = x / |x|, inv [m] = 1 / |x| saved; backward dx = (dy - y <y, dy>) inv.
void normalize_rows_fwd(const float* x, float* y, float* inv, int m, int n);
void normalize_rows_bwd(const float* y, const float* inv, const float* dy, float* dx, int m, int n);
void col_sums(const float* x, float* out, int m, int n);  // out += sum_i x[i, :]

void sigmoid_fwd(const float* x, float* y, std::int64_t n);
void sigmoid_bwd(const float* y, const float* dy, float* dx, std::int64_t n);  // dx = dy y (1 - y)

// Binary cross-entropy on probabilities: mean over rows with mask != 0 (mask may be null).
// Writes dp (gradient of weight * mean loss). Returns the mean loss.
double bce(
    const float* p, const float* t, const float* mask, float* dp, std::int64_t n, float weight
);
double binary_accuracy(const float* p, const float* t, const float* mask, std::int64_t n);

// Unit-sphere helpers for parameters stored [rows, cols]; by_cols: every column is a unit
// vector, else every row.
void sphere_normalize(float* w, int rows, int cols, bool by_cols);
void sphere_project(const float* w, float* g, int rows, int cols, bool by_cols);  // g -= w <w, g>

struct AdamArgs {
    float lr, beta1, beta2, eps, weight_decay;
    float bias1, bias2;  // 1 - beta^t
};
void adam_step(float* w, const float* g, float* m, float* v, std::int64_t n, const AdamArgs& a);

double sum_squares(const float* x, std::int64_t n);
void   scale(float* x, std::int64_t n, float a);
void   fill(float* x, std::int64_t n, float v);
void   axpy(const float* x, float* y, std::int64_t n, float a);  // y += a x
double dot(const float* x, const float* y, std::int64_t n);

// ---- nGPT --------------------------------------------------------------------------------

void softplus_fwd(const float* u, float* y, std::int64_t n);                    // log(1 + e^u)
void softplus_bwd(const float* u, const float* dy, float* du, std::int64_t n);  // du = dy s(u)
void temperature_fwd(
    const float* c, const float* g, const float* b, float* u, float* t, int m, int groups
);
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
);

// SinCos on m rows of `groups` groups of 2P values (z_a = first P, z_r = last P):
//   theta_i = kappa_g pi z_a,i (+ pos * rope_theta^(-i / P) when seq > 0, pos = row % seq)
//   r_i     = sqrt(softmax_i(t[row, g] z_r,i))
//   y       = [r sin(theta), r cos(theta)]            -> every group of y has unit norm
void sincos_fwd(
    const float* z,
    const float* t,
    const float* kappa,
    float*       y,
    int          m,
    int          groups,
    int          P,
    int          seq,
    float        rope_theta
);
// Writes dz, dt [m, groups]; dkappa [groups] +=. Uses y (no recomputation of sin / cos).
void sincos_bwd(
    const float* z,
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
);

// nGPT stream update on m rows of d: out = normalize(h + sigmoid(alpha) (y - h)).
// inv [m] = 1 / |h + sigmoid(alpha) (y - h)| is saved for the backward.
void stream_update_fwd(
    const float* h, const float* y, const float* alpha, float* out, float* inv, int m, int d
);
// Writes dh, dy; dalpha [d] +=.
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
);

// Causal attention, q k v o [B, T, H * dh], probs [B, H, T, T] (row i uses j <= i, and
// j > i - window when window > 0; entries outside are not written):
//   s_ij = tau_h <q_i, k_j>,  p = softmax_j(s),  o_i = sum_j p_ij v_j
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
);
// Writes dq, dk, dv; dtau [H] +=.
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
);

// Banded causal attention (window W > 0): query i sees keys j = i - W + 1 + w, w in [0, W)
// (j >= 0). probs [B, H, T, W]: entry w of row i belongs to key i - W + 1 + w (0 when j < 0).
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
);
// Writes dq, dk, dv; dtau [H] +=.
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
);

// y = a * b elementwise.
void mul(const float* a, const float* b, float* y, std::int64_t n);

// RG-LRU (Griffin) recurrence over [B, T, d]: a_t = exp(-c r_t exp(nu)) (= lambda^(c r_t),
// lambda = exp(-exp(nu))), h_t = a_t h_{t-1} + sqrt(1 - a_t^2) v_t from h0 [B, d]; last = h_{T-1}.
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
);
// Writes dv, dr; dnu [d] +=. No gradient to h0.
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
);

// The gated LRU (see ops.hpp): one pass forward, one backward. W = d for a real state, 2 d with
// theta.
struct GatedLruArgs {
    const float *u, *i, *r, *o;  // [B, T, W], r [B, T, d]
    const float *bi, *br, *bo;   // [W], br [d]
    const float *nu, *theta;     // [d], theta null for a real state
    const float* h0;             // [B, W]
    int          B, T, d;
    float        c;
};
struct GatedLruGradArgs {
    float *u, *i, *r, *o;              // written; may alias dz or the inputs of the same name
    float *bi, *br, *bo, *nu, *theta;  // added to
};
void gated_lru_fwd(const GatedLruArgs& x, float* h, float* last, float* z);
void gated_lru_bwd(
    const GatedLruArgs& x, const float* h, const float* dz, const GatedLruGradArgs& grad
);

// Real diagonal LRU over [B, T, d], one decay per channel: lambda = exp(-exp(nu)),
//   h_t = lambda h_{t-1} + sqrt(1 - lambda^2) x_t,  h_{-1} = h0 [B, d]; last [B, d] = h_{T-1}.
void lru_fwd(
    const float* x, const float* nu, const float* h0, float* h, float* last, int B, int T, int d
);
// Writes dx; dnu [d] +=. No gradient to h0 (carried state is detached).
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
);

// Complex diagonal LRU over [B, T, 2w], lambda = exp(-exp(nu) + i theta) per channel.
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
);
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
);

// Rows of a table: y[i] = w[ids[i]]; backward dw[ids[i]] += dy[i].
void embedding_fwd(
    const std::int32_t* ids, const float* w, float* y, std::int64_t n, int d, int vocab
);
void embedding_bwd(const std::int32_t* ids, const float* dy, float* dw, std::int64_t n, int d);

// Softmax cross-entropy over m rows of V logits with integer targets; mean over rows with
// mask != 0 (mask may be null). Writes dlogits (gradient of weight * mean). Returns the mean.
double softmax_xent(
    const float*        logits,
    const std::int32_t* target,
    const float*        mask,
    float*              dlogits,
    std::int64_t        m,
    int                 V,
    float               weight
);
// nll[r] = -log softmax(logits[r])[target[r]]; dlogits[r] = weight[r] * d nll[r] / d logits[r].
// dlogits (and then weight) may be null.
void weighted_xent(
    const float*        logits,
    const std::int32_t* target,
    const float*        weight,
    float*              nll,
    float*              dlogits,
    std::int64_t        m,
    int                 V
);
double token_accuracy(
    const float* logits, const std::int32_t* target, const float* mask, std::int64_t m, int V
);
// Share of the B sequences (T rows each) whose every masked token has argmax == target.
// Sequences with no masked token are skipped.
double sequence_accuracy(
    const float* logits, const std::int32_t* target, const float* mask, int B, int T, int V
);

// ---- Euclidean (pre-norm residual) building blocks --------------------------------------------

// RMSNorm over rows of x [m, n]: inv_i = 1 / sqrt(mean_j x_ij^2 + eps), y = x inv w (w [n]).
void rmsnorm_fwd(const float* x, const float* w, float* y, float* inv, int m, int n, float eps);
// Writes dx; dw [n] +=.
void rmsnorm_bwd(
    const float* x,
    const float* w,
    const float* inv,
    const float* dy,
    float*       dx,
    float*       dw,
    int          m,
    int          n
);

// SwiGLU on packed z [m, 2f] = [gate | up]: y [m, f] = silu(gate) * up, silu(g) = g sigmoid(g).
void swiglu_fwd(const float* z, float* y, int m, int f);
void swiglu_bwd(const float* z, const float* dy, float* dz, int m, int f);

// Per-pair gate on x [m, 2w] (w first parts, then w second parts) with g [m, w]:
//   y[i, j] = x[i, j] g[i, j mod w].  Backward: dx = dy g;  dg[i, k] = sum over the pair of dy x.
void pair_mul_fwd(const float* x, const float* g, float* y, int m, int w);
void pair_mul_bwd(
    const float* x, const float* g, const float* dy, float* dx, float* dg, int m, int w
);

// Muon helpers (n elements; part has ceil(n / 256) entries, one per 256-element chunk):
//   momentum:  m = beta m + g;  u = g + beta m;  part[k] = sum of u^2 over chunk k
//   normalize: x *= 1 / sqrt(sum(part) + eps)
//   lincomb:   out = a x + b y   (out may alias x or y)
//   update:    w = keep w - lr o;  g = 0
// trans: u is written transposed (u [cols, rows] for g, m [rows, cols]); muon_update reads o the
// same way. part sums are over 256-element chunks of g's order.
void muon_momentum(
    const float* g, float* m, float* u, float* part, int rows, int cols, bool trans, float beta
);
void muon_normalize(float* x, const float* part, std::int64_t nparts, std::int64_t n, float eps);
void lincomb(const float* x, const float* y, float* out, std::int64_t n, float a, float b);
void muon_update(
    float* w, float* g, const float* o, int rows, int cols, bool trans, float lr, float keep
);
// Batched GEMM with epilogue, problem i: C = beta op(A) op(B) + alpha E (E read only if alpha !=
// 0), op(A)[r, p] = a[r ars + p acs], op(B)[p, j] = b[p brs + j bcs], C and E row stride crs.
struct GemmProblem {
    const float* a;
    int          ars, acs;
    const float* b;
    int          brs, bcs;
    float*       c;
    const float* e;
    int          crs, m, n, k;
    float        alpha, beta;
};
void gemm_batched(const GemmProblem* p, int count);

// Complex gated LRU with input-dependent rotation. p [B, T, 4w] per token = [a | theta | ur | ui]
// (w each); per channel k: g = sigmoid(a_k),
//   h_k = g e^(i theta_k) h_k(previous) + (1 - g) (ur_k + i ui_k)
// from h0 [B, 2w]; h [B, T, 2w] = [w real parts | w imaginary parts]; last [B, 2w] = h_{T-1}.
void cglru_fwd(const float* p, const float* h0, float* h, float* last, int B, int T, int w);
// Writes dp [B, T, 4w] (gradients of a, theta, ur, ui). No gradient to h0.
void cglru_bwd(
    const float* p, const float* h0, const float* h, const float* dh, float* dp, int B, int T, int w
);

// Columns: y [m, na + nb] = [a | b];  split writes a, b from y.
void concat_cols(const float* a, const float* b, float* y, int m, int na, int nb);
void split_cols(const float* y, float* a, float* b, int m, int na, int nb);

// GELU (exact): y = x Phi(x) = 0.5 x (1 + erf(x / sqrt 2)); dx = dy (Phi(x) + x phi(x)).
// RoPE on x [rows, H * dh] with rows = B * T (position = row % T), rotate-half pairs
// (e, e + dh / 2) of each head by pos * theta^(-2 e / dh). sign = -1 rotates back (backward).
void rope(
    const float* x, float* y, int rows, int T, int H, int dh, float theta, float sign, int offset
);
// Decoding: cache[b, t, :] = x[b, 0, :] (x [B, 1, d], cache [B, Tmax, d]).
void cache_write(const float* x, float* cache, int B, int Tmax, int d, int t);
// One query per row over the cached keys / values (positions max(0, t - window + 1) .. t,
// window 0 = all): o[b, h] = softmax_j(scale_h <q, k_j>) v_j. q, o [B, H * dh].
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
);
// Per-row scale: y[r, :] (+)= g[r] x[r, :]; row dots: out[r] = <a[r, :], b[r, :]>.
void scale_rows(const float* x, const float* g, float* y, int m, int n, bool accumulate);
void row_dots(const float* a, const float* b, float* out, int m, int n);
void gelu_fwd(const float* x, float* y, std::int64_t n);
void gelu_bwd(const float* x, const float* dy, float* dx, std::int64_t n);

// Complex gated LRU over v [B, T, 2w] (per token: w real parts, then w imaginary parts),
// recurrence gate r [B, T, w], per channel nu, theta [w]:
//   a_t = exp(c r_t (-exp(nu) + i theta)),  h_t = a_t h_{t-1} + sqrt(1 - |a_t|^2) v_t
// (complex multiply), from h0 [B, 2w]; h [B, T, 2w], last [B, 2w] = h_{T-1}.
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
);
// Writes dv, dr; dnu, dtheta [w] +=. No gradient to h0.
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
);

}  // namespace ml::cpu
