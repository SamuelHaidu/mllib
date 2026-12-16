#pragma once
// iGPU implementations of ml::ops (shape checks happen in ops.cpp before dispatch). Only
// compiled with the backend.

#include "ml/kernels/cpu.hpp"
#include "ml/ops.hpp"
#include "ml/tensor.hpp"

namespace ml::igpu {

void gemm(
    const Tensor& a, const Tensor& b, Tensor& c, int m, int n, int k, bool ta, bool tb, bool acc
);
void add_row_vector(Tensor& y, const Tensor& v);
void mul_row_vector(Tensor& y, const Tensor& v);
void col_sums(const Tensor& x, Tensor& out);
void col_dots(const Tensor& a, const Tensor& b, Tensor& out);
void normalize_rows_fwd(const Tensor& x, Tensor& y, Tensor& inv);
void normalize_rows_bwd(const Tensor& y, const Tensor& inv, const Tensor& dy, Tensor& dx);
void sigmoid_fwd(const Tensor& x, Tensor& y);
void sigmoid_bwd(const Tensor& y, const Tensor& dy, Tensor& dx);
void softplus_fwd(const Tensor& u, Tensor& y);
void softplus_bwd(const Tensor& u, const Tensor& dy, Tensor& du);
void temperature_fwd(
    const Tensor& c, const Tensor& g, const Tensor& b, Tensor& u, Tensor& t, int m, int groups
);
void temperature_bwd(
    const Tensor& c,
    const Tensor& u,
    const Tensor& g,
    const Tensor& b,
    const Tensor& dt,
    Tensor&       dc,
    Tensor&       dg,
    Tensor&       db,
    int           m,
    int           groups
);
void sincos_fwd(
    const Tensor& z,
    const Tensor& t,
    const Tensor& kappa,
    Tensor&       y,
    int           groups,
    int           P,
    int           seq,
    float         theta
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
    int           groups,
    int           P
);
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
void attention_fwd(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& tau,
    Tensor&       o,
    Tensor&       probs,
    int           B,
    int           T,
    int           H,
    int           dh,
    int           window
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
    int           B,
    int           T,
    int           H,
    int           dh,
    int           window
);
void mul(const Tensor& a, const Tensor& b, Tensor& y);
void clru_fwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           w
);
void clru_bwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dx,
    Tensor&       dnu,
    Tensor&       dtheta,
    int           B,
    int           T,
    int           w
);
void gated_lru_fwd(const ops::GatedLru& x, Tensor& h, Tensor& last, Tensor& z, int B, int T, int d);
void gated_lru_bwd(
    const ops::GatedLru& x,
    const Tensor&        h,
    const Tensor&        dz,
    ops::GatedLruGrads&  grad,
    int                  B,
    int                  T,
    int                  d
);
void rglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           d,
    float         c
);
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
    int           B,
    int           T,
    int           d,
    float         c
);
void crglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           w,
    float         c
);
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
    int           B,
    int           T,
    int           w,
    float         c
);
void rmsnorm_fwd(const Tensor& x, const Tensor& w, Tensor& y, Tensor& inv, float eps);
void rmsnorm_bwd(
    const Tensor& x, const Tensor& w, const Tensor& inv, const Tensor& dy, Tensor& dx, Tensor& dw
);
void swiglu_fwd(const Tensor& z, Tensor& y);
void muon_momentum(
    const Tensor& g, Tensor& m, Tensor& u, Tensor& part, int rows, int cols, bool trans, float beta
);
void muon_normalize(Tensor& x, const Tensor& part, float eps);
void lincomb(const Tensor& x, const Tensor& y, Tensor& out, float a, float b);
void muon_update(
    Tensor& w, Tensor& g, const Tensor& o, int rows, int cols, bool trans, float lr, float keep
);
void gemm_batched(ops::GemmBatch& gb, const std::vector<cpu::GemmProblem>& probs);
// Fills ns.groups with the items that suit the assembly GEMMs and returns the others.
std::vector<ops::NewtonSchulz::Item*> newton_schulz_groups(ops::NewtonSchulz& ns);
void newton_schulz(ops::NewtonSchulz& ns, const ops::NewtonSchulz::Group& group, int steps);
void cglru_fwd(const Tensor& p, const Tensor& h0, Tensor& h, Tensor& last, int B, int T, int w);
void cglru_bwd(
    const Tensor& p,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dp,
    int           B,
    int           T,
    int           w
);
void concat_cols(const Tensor& a, const Tensor& b, Tensor& y);
void split_cols(const Tensor& y, Tensor& a, Tensor& b);
void pair_mul_fwd(const Tensor& x, const Tensor& gate, Tensor& y);
void pair_mul_bwd(const Tensor& x, const Tensor& gate, const Tensor& dy, Tensor& dx, Tensor& dg);
void rope(
    const Tensor& x, Tensor& y, int rows, int T, int H, int dh, float theta, float sign, int offset
);
void cache_write(const Tensor& x, Tensor& cache, int B, int Tmax, int d, int t);
void attend_one(
    const Tensor& q,
    const Tensor& kc,
    const Tensor& vc,
    const Tensor& scale,
    Tensor&       o,
    int           B,
    int           Tmax,
    int           H,
    int           dh,
    int           t,
    int           window
);
void scale_rows(const Tensor& x, const Tensor& g, Tensor& y, bool accumulate);
void row_dots(const Tensor& a, const Tensor& b, Tensor& out);
void gelu_fwd(const Tensor& x, Tensor& y);
void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx);
void swiglu_bwd(const Tensor& z, const Tensor& dy, Tensor& dz);
void lru_fwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           d
);
void lru_bwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dx,
    Tensor&       dnu,
    int           B,
    int           T,
    int           d
);
void  embedding_fwd(const Tensor& ids, const Tensor& w, Tensor& y, int n, int d, int vocab);
void  embedding_bwd(const Tensor& ids, const Tensor& dy, Tensor& dw, int n, int d, int vocab);
float bce(const Tensor& p, const Tensor& t, const Tensor& mask, Tensor& dp, float weight);
float binary_accuracy(const Tensor& p, const Tensor& t, const Tensor& mask);
float softmax_xent(
    const Tensor& logits,
    const Tensor& target,
    const Tensor& mask,
    Tensor&       dl,
    int           m,
    int           V,
    float         weight
);
void weighted_xent(
    const Tensor& logits,
    const Tensor& target,
    const Tensor& weight,
    Tensor&       nll,
    Tensor&       dl,
    int           m,
    int           V
);
float token_accuracy(const Tensor& logits, const Tensor& target, const Tensor& mask, int m, int V);
float sequence_accuracy(
    const Tensor& logits, const Tensor& target, const Tensor& mask, int B, int T, int V
);
void   fill(Tensor& x, float v);
void   copy(const Tensor& src, Tensor& dst);
void   scale(Tensor& x, float a);
void   scale_by(Tensor& x, const Tensor& s);
void   axpy(const Tensor& x, Tensor& y, float a);
void   dot_acc(const Tensor& x, const Tensor& y, Tensor& out);
double dot(const Tensor& x, const Tensor& y);
void   adam_step(Tensor& w, const Tensor& g, Tensor& m, Tensor& v, const cpu::AdamArgs& a);
void   sphere_project(const Tensor& w, Tensor& g, int rows, int cols, bool by_cols);
void   sphere_normalize(Tensor& w, int rows, int cols, bool by_cols);
void   sum_squares_acc(const std::vector<const Tensor*>& xs, Tensor& out);
void   adam_multi(const std::vector<ops::AdamItem>& items, const cpu::AdamArgs& a);
void   sphere_adam(const std::vector<ops::SphereAdamItem>& items, const cpu::AdamArgs& a);

}  // namespace ml::igpu
