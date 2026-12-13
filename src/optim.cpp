#include "ml/optim.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "ml/kernels/cpu.hpp"
#include "ml/ops.hpp"
#include "ml/profile.hpp"

namespace ml {

float StableDecay::at(std::int64_t step) const {
    if (step < c_.warmup) {
        return c_.peak_lr * static_cast<float>(step + 1) / static_cast<float>(c_.warmup);
    }
    if (step < c_.decay_start) {
        return c_.peak_lr;
    }
    const double t = std::min(
        1.0,
        static_cast<double>(step - c_.decay_start)
            / static_cast<double>(std::max<std::int64_t>(c_.decay_steps, 1))
    );
    const double c = 0.5 * (1.0 + std::cos(3.14159265358979 * t));
    return static_cast<float>(c_.min_lr + ((c_.peak_lr - c_.min_lr) * c));
}

float CosineRestarts::at(std::int64_t step) const {
    if (step < c_.warmup) {
        return c_.peak_lr * static_cast<float>(step + 1) / static_cast<float>(c_.warmup);
    }
    double t    = static_cast<double>(step - c_.warmup);
    double len  = static_cast<double>(c_.cycle);
    double peak = c_.peak_lr;
    while (t >= len) {  // a few cycles at most: a loop is clearer than the closed form
        t -= len;
        len *= c_.cycle_mult;
        peak *= c_.peak_decay;
    }
    const double cos01 = 0.5 * (1.0 + std::cos(std::numbers::pi * t / len));
    return static_cast<float>(c_.min_lr + (peak - c_.min_lr) * cos01);
}

Adam::Adam(std::shared_ptr<const LrSchedule> lr, AdamConfig c) : lr_(std::move(lr)), c_(c) {
}
Adam::Adam(float lr, AdamConfig c) : Adam(std::make_shared<ConstantLr>(lr), c) {
}

void Adam::bind(const std::vector<Parameter*>& params) {
    params_.clear();
    m_.clear();
    v_.clear();
    muon_.clear();
    grads_.clear();
    for (Parameter* p : params) {
        if (!p->trainable) {
            continue;
        }
        params_.push_back(p);
        m_.push_back(Tensor::zeros(p->shape, DType::F32, p->value.device()));
        v_.push_back(Tensor::zeros(p->shape, DType::F32, p->value.device()));
        MuonBuffers mb;
        bool        excluded = false;
        for (const std::string& e : c_.muon_exclude) {
            excluded = excluded || p->name.find(e) != std::string::npos;
        }
        if (c_.muon && p->manifold == Manifold::Euclidean && p->decay && p->shape.rank() == 2
            && !excluded) {
            const std::int64_t rows = p->shape[0], cols = p->shape[1];
            const std::int64_t tall = std::max(rows, cols), small = std::min(rows, cols);
            const Device       d = p->value.device();
            mb.on                = true;
            mb.trans             = rows < cols;
            mb.x                 = v_.back().view({tall, small});  // Adam's v is unused here
            mb.x2                = Tensor::zeros({tall, small}, DType::F32, d);
            mb.gram              = Tensor::zeros({small, small}, DType::F32, d);
            mb.poly              = Tensor::zeros({small, small}, DType::F32, d);
            mb.part              = Tensor::zeros({(p->value.numel() + 255) / 256}, DType::F32, d);
        }
        muon_.push_back(std::move(mb));
    }
    muon_bind();
}

// Quintic Newton-Schulz (Keller Jordan): X <- a X + (b G + c G^2) X with G = X^T X (X tall), as
// three batched GEMMs per iteration: G = X^T X;  P = c G G + b G;  X' = X P + a X.
void Adam::muon_bind() {
    constexpr float a = 3.4445F, b = -4.7750F, c = 2.0315F;
    for (int par = 0; par < 2; ++par) {
        ns_gram_[par] = {};
        ns_step_[par] = {};
    }
    ns_poly_ = {};
    for (MuonBuffers& mb : muon_) {
        if (!mb.on) {
            continue;
        }
        for (int par = 0; par < 2; ++par) {
            Tensor& cur  = par == 0 ? mb.x : mb.x2;
            Tensor& next = par == 0 ? mb.x2 : mb.x;
            ns_gram_[par].items.push_back({&cur, true, &cur, false, &mb.gram, nullptr, 0.0F, 1.0F});
            ns_step_[par].items.push_back({&cur, false, &mb.poly, false, &next, &cur, a, 1.0F});
        }
        ns_poly_.items.push_back({&mb.gram, false, &mb.gram, false, &mb.poly, &mb.gram, b, c});
    }
}

void Adam::muon_update_all(float lr) {
    for (std::size_t i = 0; i < params_.size(); ++i) {
        MuonBuffers& mb = muon_[i];
        if (mb.on) {
            ops::muon_momentum(params_[i]->grad, m_[i], mb.x, mb.part, mb.trans, c_.muon_momentum);
            ops::muon_normalize(mb.x, mb.part, 1e-14F);
        }
    }
    for (int k = 0; k < c_.muon_ns_steps; ++k) {
        ops::gemm_batched(ns_gram_[k % 2]);
        ops::gemm_batched(ns_poly_);
        ops::gemm_batched(ns_step_[k % 2]);
    }
    const bool in_x2 = c_.muon_ns_steps % 2 == 1;
    for (std::size_t i = 0; i < params_.size(); ++i) {
        MuonBuffers& mb = muon_[i];
        if (!mb.on) {
            continue;
        }
        Parameter&  p    = *params_[i];
        const auto  rows = static_cast<float>(p.shape[0]), cols = static_cast<float>(p.shape[1]);
        const float scale = 0.2F * std::sqrt(std::max(rows, cols));
        const float keep  = p.decay ? 1.0F - (lr * c_.weight_decay) : 1.0F;
        // the result is tall; muon_update reads it transposed back for wide matrices
        ops::muon_update(p.value, p.grad, in_x2 ? mb.x2 : mb.x, mb.trans, lr * scale, keep);
    }
}

float Adam::step() {
    // Global gradient norm, accumulated on the parameters' device: one host read per step.
    Tensor sq =
        Tensor::zeros({1}, DType::F32, params_.empty() ? Device::cpu() : params_[0]->grad.device());
    if (grads_.size() != params_.size()) {
        grads_.clear();
        for (const Parameter* p : params_) {
            grads_.push_back(&p->grad);
        }
    }
    ops::sum_squares_acc(grads_, sq);
    const auto norm = static_cast<float>(std::sqrt(static_cast<double>(sq.f32()[0])));
    if (c_.clip_norm > 0 && norm > c_.clip_norm) {
        for (Parameter* p : params_) {
            ops::scale(p->grad, c_.clip_norm / norm);
        }
    }
    ++step_;
    cpu::AdamArgs a{};
    a.lr    = lr_->at(step_ - 1);
    a.beta1 = c_.beta1;
    a.beta2 = c_.beta2;
    a.eps   = c_.eps;
    a.bias1 = 1.0F - std::pow(c_.beta1, static_cast<float>(step_));
    a.bias2 = 1.0F - std::pow(c_.beta2, static_cast<float>(step_));
    std::vector<ops::AdamItem> flat;
    for (std::size_t i = 0; i < params_.size(); ++i) {
        Parameter& p      = *params_[i];
        const bool sphere = p.manifold != Manifold::Euclidean;
        if (muon_[i].on) {
            continue;  // all Muon matrices together below
        }
        if (sphere) {  // project, update, retract, zero grad (one fused op)
            ops::sphere_adam(p.value, p.grad, m_[i], v_[i], a, p.manifold == Manifold::SphereCols);
            continue;
        }
        flat.push_back({&p.value, &p.grad, &m_[i], &v_[i], p.decay});
    }
    a.weight_decay = c_.weight_decay;
    if (!flat.empty()) {
        ops::adam_multi(flat, a);  // all Euclidean parameters in one call
    }
    if (!ns_poly_.items.empty()) {
        muon_update_all(a.lr);
    }
    return norm;
}

}  // namespace ml
