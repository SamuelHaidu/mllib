#pragma once

#include <vector>
// Tensor-level ops: check shapes, dispatch on the device, call the kernel, and record the
// call (time, FLOPs, bytes) in the profiler. No autograd: layers call the forward and
// backward op explicitly. Outputs are preallocated by the caller (usually from the
// Workspace).
//
// Matrix view: a tensor [..., n] is a matrix [outer, inner] with inner = the last dim, so a
// sequence batch [B, T, d] is [B * T, d] for every row-wise op.

#include "ml/kernels/cpu.hpp"
#include "ml/tensor.hpp"

namespace ml::ops {

// c (+)= op(a) op(b) on the matrix views of a, b, c.
void gemm(
    const Tensor& a, const Tensor& b, Tensor& c, bool ta = false, bool tb = false, bool acc = false
);
void add_row_vector(Tensor& y, const Tensor& v);  // y[i, :] += v
void col_sums(const Tensor& x, Tensor& out);      // out += column sums (bias gradients)
void mul_row_vector(Tensor& y, const Tensor& v);  // y[i, :] *= v
void col_dots(const Tensor& a, const Tensor& b, Tensor& out);  // out += sum_i a[i, :] b[i, :]

// Every row to unit L2 norm; inv [rows] saved for the backward.
void normalize_rows_fwd(const Tensor& x, Tensor& y, Tensor& inv);
void normalize_rows_bwd(const Tensor& y, const Tensor& inv, const Tensor& dy, Tensor& dx);

void sigmoid_fwd(const Tensor& x, Tensor& y);
void sigmoid_bwd(const Tensor& y, const Tensor& dy, Tensor& dx);
void softplus_fwd(const Tensor& u, Tensor& y);
void softplus_bwd(const Tensor& u, const Tensor& dy, Tensor& du);
// SinCos temperature, fused. c [m, groups] (cosines), g, b [groups]:
//   u = g c, t = softplus(u) + softplus(b).
// Backward from dt: dc = dt s(u) g (dc may alias nothing else), dg += sum_rows dt s(u) c,
// db += s(b) sum_rows dt (s = sigmoid).
void temperature_fwd(const Tensor& c, const Tensor& g, const Tensor& b, Tensor& u, Tensor& t);
void temperature_bwd(
    const Tensor& c,
    const Tensor& u,
    const Tensor& g,
    const Tensor& b,
    const Tensor& dt,
    Tensor&       dc,
    Tensor&       dg,
    Tensor&       db
);

// SinCos activation (see kernels/cpu.hpp): z [..., groups * 2P], t [..., groups],
// kappa [groups]. rope: add the position phase; positions come from z's dim 1 ([B, T, ...]).
void sincos_fwd(
    const Tensor& z,
    const Tensor& t,
    const Tensor& kappa,
    Tensor&       y,
    int           groups,
    bool          rope,
    float         rope_theta
);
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
);

// out = normalize(h + sigmoid(alpha) (y - h)) per row; inv [rows] saved for backward.
void stream_update_fwd(
    const Tensor& h, const Tensor& y, const Tensor& alpha, Tensor& out, Tensor& inv
);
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
);

// Shape of the attention probabilities of q [B, T, H * dh], which attention_fwd keeps for
// attention_bwd. window = 0: [B, H, S, S], S = T rounded up to a multiple of 32; how the T x T
// entries lie in it is up to the device. window > 0: [B, H, T, window].
Shape attention_probs_shape(const Shape& q, std::int64_t heads, int window = 0);

// Causal attention on [B, T, H * dh]. window = 0: all earlier tokens.
// window > 0: token i attends to the last `window` tokens (i - window, i], banded: probs
// [B, H, T, window] (entry w of row i = key i - window + 1 + w), memory and work O(T window).
void attention_fwd(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& tau,
    Tensor&       o,
    Tensor&       probs,
    int           window = 0
);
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
    int           window = 0
);

void mul(const Tensor& a, const Tensor& b, Tensor& y);  // y = a * b elementwise

// RG-LRU recurrence (Griffin) over v, r [B, T, d] (r = recurrence gate in (0, 1)):
//   a_t = lambda^(c r_t), lambda = exp(-exp(nu)) per channel,
//   h_t = a_t h_{t-1} + sqrt(1 - a_t^2) v_t, starting from h0 [B, d]; last = h_{T-1}.
void rglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    float         c
);
// Writes dv, dr; dnu +=. h0 gets no gradient.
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
);

// The same recurrence with its three gates in one pass over the data, s = sigmoid:
//   h_t = a_t h_{t-1} + sqrt(1 - |a_t|^2) s(i_t + bi) u_t,  a_t = lambda^(c s(r_t + br)),
//   z_t = s(o_t + bo) h_t.
// Without theta the state is real, lambda = exp(-exp(nu)). With theta it is complex, lambda =
// exp(-exp(nu) + i theta), and everything but r, br, nu and theta has 2 d entries per token: d real
// parts, then d imaginary parts.
struct GatedLru {
    Tensor u, i, r, o;  // [B, T, d]: input; logits of the input, recurrence and output gates
    Tensor bi, br, bo;  // [d]
    Tensor nu, theta;   // [d]; theta undefined: real state
    Tensor h0;          // [B, d]
    float  c = 8.0F;
};
struct GatedLruGrads {
    Tensor u, i, r, o;             // written; may be dz or the tensors of the same name in GatedLru
    Tensor bi, br, bo, nu, theta;  // added to
};
void gated_lru_fwd(const GatedLru& x, Tensor& h, Tensor& last, Tensor& z);
void gated_lru_bwd(const GatedLru& x, const Tensor& h, const Tensor& dz, GatedLruGrads& grad);

// Complex gated LRU (see kernels/cpu.hpp crglru_fwd): v, h [B, T, 2w] (w real parts then w
// imaginary parts per token), r [B, T, w], nu, theta [w], h0, last [B, 2w].
void crglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    float         c
);
// Writes dv, dr; dnu, dtheta +=. h0 gets no gradient.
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
);

// RMSNorm over rows: y = x w / sqrt(mean(x^2) + eps); inv [rows] saved for the backward.
void rmsnorm_fwd(const Tensor& x, const Tensor& w, Tensor& y, Tensor& inv, float eps);
// Writes dx; dw +=.
void rmsnorm_bwd(
    const Tensor& x, const Tensor& w, const Tensor& inv, const Tensor& dy, Tensor& dx, Tensor& dw
);
// SwiGLU on packed z [..., 2f] = [gate | up]: y [..., f] = silu(gate) up.
void swiglu_fwd(const Tensor& z, Tensor& y);
// Muon helpers (see kernels/cpu.hpp); part has ceil(n / 256) entries.
// trans: u written transposed (g, m [rows, cols], u [cols, rows]); muon_update reads o likewise.
void muon_momentum(const Tensor& g, Tensor& m, Tensor& u, Tensor& part, bool trans, float beta);
void muon_normalize(Tensor& x, const Tensor& part, float eps);
void lincomb(const Tensor& x, const Tensor& y, Tensor& out, float a, float b);
void muon_update(Tensor& w, Tensor& g, const Tensor& o, bool trans, float lr, float keep);
// Batched GEMM with epilogue: per item C = beta op(A) op(B) + alpha E (E used when alpha != 0;
// E may be C itself only if it is not also A or B). One launch on the iGPU for all items; the
// descriptor table is built on the first call (the item set must not change afterwards).
struct GemmBatch {
    struct Item {
        const Tensor* a;
        bool          ta;
        const Tensor* b;
        bool          tb;
        Tensor*       c;
        const Tensor* e;  // nullptr: none
        float         alpha, beta;
    };
    std::vector<Item> items;
    Tensor            table;  // iGPU descriptors, built lazily
    int               max_m = 0, max_n = 0;
};
void gemm_batched(GemmBatch& g);

// Quintic Newton-Schulz (Keller Jordan), the orthogonalization of Muon: `steps` times
// X <- X (a I + b G + c G G) with G = X^T X, for all items. The iGPU runs sizes that suit the
// assembly GEMMs on them, the rest goes through gemm_batched. The first call prepares the batches:
// the items must not change afterwards.
struct NewtonSchulz {
    static constexpr float a = 3.4445F, b = -4.7750F, c = 2.0315F;
    struct Item {
        Tensor x, next;     // [m, n], m >= n; X alternates between the two, starting in x
        Tensor gram, poly;  // [n, n] scratch
    };
    std::vector<Item> items;
    static Tensor&    result(Item& item, int steps) { return steps % 2 == 0 ? item.x : item.next; }

    struct Group {  // items with the same n, for the assembly GEMMs
        std::vector<std::size_t> items;
        Tensor                   table;
    };
    std::vector<Group> groups;
    GemmBatch          gram[2], poly, step[2];  // the others; [parity]: X in x or in next
    bool               ready = false;
};
void newton_schulz(NewtonSchulz& ns, int steps);

// Complex gated LRU with input-dependent rotation (see kernels/cpu.hpp cglru_fwd):
// p [B, T, 4w] = [a | theta | ur | ui], h0, last [B, 2w], h [B, T, 2w].
void cglru_fwd(const Tensor& p, const Tensor& h0, Tensor& h, Tensor& last);
void cglru_bwd(const Tensor& p, const Tensor& h0, const Tensor& h, const Tensor& dh, Tensor& dp);
// y [..., na + nb] = [a | b] on the last dim; split is the inverse.
void concat_cols(const Tensor& a, const Tensor& b, Tensor& y);
void split_cols(const Tensor& y, Tensor& a, Tensor& b);

// Per-pair gate: x, y [..., 2w] (w first parts, then w second parts), g [..., w].
void pair_mul_fwd(const Tensor& x, const Tensor& g, Tensor& y);
void pair_mul_bwd(const Tensor& x, const Tensor& g, const Tensor& dy, Tensor& dx, Tensor& dg);
// RoPE (rotate-half) on x [B, T, heads * dh]; rope_bwd rotates the gradient back.
// offset: position of x's first time step (decoding one token at position t: offset = t).
void rope_fwd(const Tensor& x, Tensor& y, int heads, float theta, int offset = 0);
// Decoding with a KV cache: cache [B, Tmax, d], x [B, 1, d] written at time step t.
void cache_write(const Tensor& x, Tensor& cache, int t);
// One query per row (q, o [B, 1, heads * dh]) over cache positions .. t (last `window`, 0 = all).
void attend_one(
    const Tensor& q,
    const Tensor& kc,
    const Tensor& vc,
    const Tensor& scale,
    Tensor&       o,
    int           t,
    int           window
);
void rope_bwd(const Tensor& dy, Tensor& dx, int heads, float theta);
// Per-row scale over the last dim: y[r, :] (+)= g[r] x[r, :], g has one entry per row.
void scale_rows(const Tensor& x, const Tensor& g, Tensor& y, bool accumulate);
// out[r] = <a[r, :], b[r, :]> (one entry per row).
void row_dots(const Tensor& a, const Tensor& b, Tensor& out);
void gelu_fwd(const Tensor& x, Tensor& y);  // exact (erf) GELU
void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx);
void swiglu_bwd(const Tensor& z, const Tensor& dy, Tensor& dz);  // dz may be z

// Real diagonal LRU over x [B, T, d], decay per channel lambda = exp(-exp(nu)):
//   h_t = lambda h_{t-1} + sqrt(1 - lambda^2) x_t, starting from h0 [B, d]; last = h_{T-1}.
void lru_fwd(const Tensor& x, const Tensor& nu, const Tensor& h0, Tensor& h, Tensor& last);
// Complex diagonal LRU over x [B, T, 2w] (w real parts, then w imaginary parts), one decay and one
// rotation per channel: lambda = exp(-exp(nu) + i theta),
//   h_t = lambda h_{t-1} + sqrt(1 - |lambda|^2) x_t, starting from h0 [B, 2w]; last = h_{T-1}.
void clru_fwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last
);
// Writes dx; dnu, dtheta +=. h0 gets no gradient.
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
);
// Writes dx; dnu +=. h0 gets no gradient.
void lru_bwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dx,
    Tensor&       dnu
);

void embedding_fwd(const Tensor& ids, const Tensor& w, Tensor& y);  // ids I32
void embedding_bwd(const Tensor& ids, const Tensor& dy, Tensor& dw);

// Losses return the mean loss and write its gradient (scaled by weight). Empty mask = all rows.
float bce(
    const Tensor& p, const Tensor& target, const Tensor& mask, Tensor& dp, float weight = 1.0F
);
float binary_accuracy(const Tensor& p, const Tensor& target, const Tensor& mask = {});
// logits [..., V], target I32 [...], mask F32 [...] or empty.
float softmax_xent(
    const Tensor& logits,
    const Tensor& target,
    const Tensor& mask,
    Tensor&       dlogits,
    float         weight = 1.0F
);
// Cross-entropy with a weight per row, for policy gradients. nll [...] = -log p(target) of every
// row. dlogits (may be the logits themselves; undefined = only nll) = the gradient of sum(weight *
// nll): weights are used as they are, of any sign, 0 = no gradient.
void weighted_xent(
    const Tensor& logits, const Tensor& target, const Tensor& weight, Tensor& nll, Tensor& dlogits
);
float token_accuracy(const Tensor& logits, const Tensor& target, const Tensor& mask = {});
// logits [B, T, V]: share of sequences whose every masked token is predicted (exact match).
// With teacher forcing this equals greedy decoding producing the whole masked answer.
float sequence_accuracy(const Tensor& logits, const Tensor& target, const Tensor& mask = {});

void   fill(Tensor& x, float v);
void   copy(const Tensor& src, Tensor& dst);  // also across devices
void   scale_by(Tensor& x, const Tensor& s);  // x *= s[0] (s: a one-element tensor)
void   dot_acc(const Tensor& x, const Tensor& y, Tensor& out);  // out[0] += <x, y>
void   scale(Tensor& x, float a);
void   axpy(const Tensor& x, Tensor& y, float a = 1.0F);  // y += a x
double dot(const Tensor& x, const Tensor& y);
double sum_squares(const Tensor& x);
// out[0] += sum over xs of ||x||^2 (all on one device; on the iGPU two launches in total).
void sum_squares_acc(const std::vector<const Tensor*>& xs, Tensor& out);

// Optimizer: Adam / AdamW update, and the unit-sphere tangent projection / retraction on the
// matrix view (unit columns when by_cols, else unit rows).
void adam_step(Tensor& w, const Tensor& g, Tensor& m, Tensor& v, const cpu::AdamArgs& a);
void sphere_project(const Tensor& w, Tensor& g, bool by_cols);
void sphere_normalize(Tensor& w, bool by_cols);
// One Riemannian Adam step for a unit-sphere parameter, fused: project g onto the tangent space,
// Adam update (no weight decay), retract (renormalize), then zero g.
// All parameters at once: on the iGPU one launch for the unit columns and one for the unit rows.
struct SphereAdamItem {
    Tensor* w;
    Tensor* g;
    Tensor* m;
    Tensor* v;
    bool    by_cols;  // unit columns, else unit rows
};
void sphere_adam(const std::vector<SphereAdamItem>& items, const cpu::AdamArgs& a);
// Adam for a list of Euclidean parameters at once (then zero their grads). a.weight_decay applies
// to the entries with decay[i] set. On the iGPU this is one launch.
struct AdamItem {
    Tensor* w;
    Tensor* g;
    Tensor* m;
    Tensor* v;
    bool    decay;
};
void adam_multi(const std::vector<AdamItem>& items, const cpu::AdamArgs& a);

}  // namespace ml::ops
