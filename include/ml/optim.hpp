#pragma once
// Optimizer and learning-rate schedules. Adam's state (step, m, v) is saved in checkpoints,
// so a resumed run continues exactly.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ml/module.hpp"
#include "ml/ops.hpp"

namespace ml {

class LrSchedule {
public:
    virtual ~LrSchedule()                     = default;
    virtual float at(std::int64_t step) const = 0;
};

class ConstantLr final : public LrSchedule {
public:
    explicit ConstantLr(float lr) : lr_(lr) {}
    float at(std::int64_t /*step*/) const override { return lr_; }

private:
    float lr_;
};

// Linear warmup, then cosine annealing with warm restarts: each cycle decays from its peak to
// min_lr; every new peak is peak_decay times the previous one, every cycle cycle_mult longer.
struct CosineRestartsConfig {
    float        peak_lr    = 1e-3F;
    float        min_lr     = 1e-4F;
    std::int64_t warmup     = 0;
    std::int64_t cycle      = 1000;
    float        cycle_mult = 1.0F;
    float        peak_decay = 1.0F;
};
class CosineRestarts final : public LrSchedule {
public:
    explicit CosineRestarts(CosineRestartsConfig c) : c_(c) {}
    float at(std::int64_t step) const override;

private:
    CosineRestartsConfig c_;
};

// Warmup-stable-decay: hold peak_lr until decay_start (after an optional linear warmup), then
// a cosine from peak_lr to min_lr over decay_steps, then min_lr. The step is the optimizer's
// step (restored on resume), so a finished run can be resumed with a decay phase appended.
struct StableDecayConfig {
    float        peak_lr     = 1e-3F;
    float        min_lr      = 1e-5F;
    std::int64_t warmup      = 0;
    std::int64_t decay_start = 0;
    std::int64_t decay_steps = 1000;
};
class StableDecay final : public LrSchedule {
public:
    explicit StableDecay(StableDecayConfig c) : c_(c) {}
    float at(std::int64_t step) const override;

private:
    StableDecayConfig c_;
};

struct AdamConfig {
    float beta1        = 0.9F;
    float beta2        = 0.999F;
    float eps          = 1e-8F;
    float weight_decay = 0.0F;  // decoupled (AdamW), only on params with decay = true
    float clip_norm    = 0.0F;  // global gradient-norm clip, 0 = off
    // Muon (Keller Jordan 2024) for hidden-layer weight matrices: Euclidean, 2-D, decay = true
    // (Dense weights), name not containing any entry of muon_exclude. Per matrix and step:
    //   m = beta m + g;  u = g + beta m (Nesterov);  O = NewtonSchulz(u / |u|)
    //   W = (1 - lr wd) W - lr 0.2 sqrt(max(rows, cols)) O
    // (the 0.2 sqrt(max) scale gives Adam-sized updates, so the same lr works). Everything else
    // (embeddings, heads, biases, norms, sphere parameters) keeps Adam / Riemannian Adam.
    bool                     muon          = false;
    float                    muon_momentum = 0.95F;
    int                      muon_ns_steps = 5;
    std::vector<std::string> muon_exclude  = {"head", "readout"};
};

// Adam / AdamW. Sphere parameters get the Riemannian variant: the gradient is projected onto
// the tangent space, the Adam step is taken, and the weights are retracted onto the sphere.
class Adam {
public:
    explicit Adam(std::shared_ptr<const LrSchedule> lr, AdamConfig c = {});
    explicit Adam(float lr, AdamConfig c = {});

    void bind(const std::vector<Parameter*>& params);  // allocates m, v
    // Clips, updates every trainable parameter, zeroes the grads. Returns the gradient norm.
    float step();

    float                          lr() const { return lr_->at(step_); }
    std::int64_t                   steps() const { return step_; }
    void                           set_steps(std::int64_t s) { step_ = s; }
    const AdamConfig&              config() const { return c_; }
    std::vector<Tensor>&           m() { return m_; }
    std::vector<Tensor>&           v() { return v_; }
    const std::vector<Parameter*>& params() const { return params_; }

private:
    std::shared_ptr<const LrSchedule> lr_;
    AdamConfig                        c_;
    std::int64_t                      step_ = 0;
    std::vector<Parameter*>           params_;
    std::vector<Tensor>               m_, v_;  // Muon parameters use v_ as Newton-Schulz scratch
    // Muon: Newton-Schulz runs on X = the Nesterov update stored tall ([max, min] of the matrix
    // shape: wide matrices transposed), ping-ponging X <-> x2; all matrices batched per stage.
    struct MuonBuffers {
        bool   on = false, trans = false;
        Tensor x, x2, gram, poly, part;
    };
    std::vector<MuonBuffers>   muon_;
    ops::GemmBatch             ns_gram_[2], ns_poly_, ns_step_[2];  // [parity]: X -> x2 or x2 -> X
    void                       muon_bind();
    void                       muon_update_all(float lr);
    std::vector<const Tensor*> grads_;  // for the one-call gradient norm
};

}  // namespace ml
