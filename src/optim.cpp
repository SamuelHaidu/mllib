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
    orthogonalize_ = {};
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
            mb.item              = orthogonalize_.items.size();
            mb.part              = Tensor::zeros({(p->value.numel() + 255) / 256}, DType::F32, d);
            orthogonalize_.items.push_back(
                {v_.back().view({tall, small}),  // Adam's v is unused here
                 Tensor::zeros({tall, small}, DType::F32, d),
                 Tensor::zeros({small, small}, DType::F32, d),
                 Tensor::zeros({small, small}, DType::F32, d)}
            );
        }
        muon_.push_back(std::move(mb));
    }
}

void Adam::muon_update_all(float lr) {
    for (std::size_t i = 0; i < params_.size(); ++i) {
        MuonBuffers& mb = muon_[i];
        if (mb.on) {
            Tensor& x = orthogonalize_.items[mb.item].x;
            ops::muon_momentum(params_[i]->grad, m_[i], x, mb.part, mb.trans, c_.muon_momentum);
            ops::muon_normalize(x, mb.part, 1e-14F);
        }
    }
    ops::newton_schulz(orthogonalize_, c_.muon_ns_steps);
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
        const Tensor& o =
            ops::NewtonSchulz::result(orthogonalize_.items[mb.item], c_.muon_ns_steps);
        ops::muon_update(p.value, p.grad, o, mb.trans, lr * scale, keep);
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
    std::vector<ops::AdamItem>       flat;
    std::vector<ops::SphereAdamItem> sphere;
    for (std::size_t i = 0; i < params_.size(); ++i) {
        Parameter& p = *params_[i];
        if (muon_[i].on) {
            continue;  // all Muon matrices together below
        }
        if (p.manifold != Manifold::Euclidean) {
            const bool by_cols = p.manifold == Manifold::SphereCols;
            sphere.push_back({&p.value, &p.grad, &m_[i], &v_[i], by_cols});
            continue;
        }
        flat.push_back({&p.value, &p.grad, &m_[i], &v_[i], p.decay});
    }
    ops::sphere_adam(sphere, a);  // project, update, retract
    a.weight_decay = c_.weight_decay;
    if (!flat.empty()) {
        ops::adam_multi(flat, a);  // all Euclidean parameters in one call
    }
    if (!orthogonalize_.items.empty()) {
        muon_update_all(a.lr);
    }
    return norm;
}

}  // namespace ml
