#pragma once
// Keras-style Model around a hand-written step. Subclass it:
//   - build layers in the constructor (add_module),
//   - write train_step(): forward, loss (value + gradient), backward in reverse,
//   - write test_step() and predict_step() (forward only).
// The base class does the rest: compile, fit / evaluate / predict, callbacks, the optimizer
// step, checkpoints (safetensors: weights + Adam moments + step + epoch) and summary().

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ml/callbacks.hpp"
#include "ml/data.hpp"
#include "ml/module.hpp"
#include "ml/optim.hpp"

namespace ml {

struct CompileOptions {
    Device                device = Device::cpu();
    std::shared_ptr<Adam> optimizer;  // required for training
    std::uint64_t         seed = 1;   // parameter init
};

struct FitOptions {
    int                                    epochs          = 1;
    std::int64_t                           steps_per_epoch = 0;  // 0 = the dataset's
    std::vector<std::shared_ptr<Callback>> callbacks;            // empty = a ProgressBar
    Dataset*                               validation       = nullptr;
    std::int64_t                           validation_steps = 0;  // 0 = the dataset's
};

struct History {
    std::vector<Logs> epochs;
};

class Model : public Module {
public:
    explicit Model(std::string name);
    ~Model() override;
    std::string        type() const override { return "Model"; }
    const std::string& name() const { return name_; }

    // ---- written by the subclass ----
    virtual Logs  train_step(const Batch& b, Context& ctx) = 0;  // forward + backward
    virtual Logs  test_step(const Batch& b, Context& ctx);       // forward + losses
    virtual Batch predict_step(const Batch& b, Context& ctx);    // forward only

    // ---- provided ----
    void compile(CompileOptions o);
    Logs train_on_batch(const Batch& b);  // reset workspace, train_step, Adam step
    // The same in two parts, for a step over several batches: accumulate_on_batch adds the
    // gradients of one batch, apply_gradients does one optimizer step (returns the gradient norm).
    Logs  accumulate_on_batch(const Batch& b);
    float apply_gradients();
    Logs  test_on_batch(const Batch& b);
    Batch predict_on_batch(const Batch& b);  // outputs live in the workspace until next call
    // Gives back the memory of the last test or predict step, for another model; the next step
    // takes it again. After training the layers still hold what their backward needed.
    void    release_memory() { ws_ = Workspace(device_); }
    History fit(Dataset& train, FitOptions o = {});
    Logs    evaluate(Dataset& data, std::int64_t steps = 0);

    // Checkpoint files are safetensors (readable from PyTorch / JAX / numpy):
    //   "<param>"                  weights (PyTorch-style names)
    //   "optim.exp_avg.<param>"    Adam first moment     (PyTorch's key names)
    //   "optim.exp_avg_sq.<param>" Adam second moment
    //   metadata: format, model, step, epoch, Adam hyperparameters
    void save(const std::string& path) const;  // full state
    void load(const std::string& path);        // full state: resumes exactly
    void save_weights(const std::string& path) const;
    void load_weights(const std::string& path);

    Adam*        optimizer() const { return opt_.get(); }
    Device       device() const { return device_; }
    int          epoch() const { return epoch_; }  // completed epochs
    std::int64_t step() const;
    bool         stop_training = false;  // set by callbacks (early stopping)

private:
    std::string           name_;
    std::shared_ptr<Adam> opt_;
    Device                device_   = Device::cpu();
    bool                  compiled_ = false;
    int                   epoch_    = 0;
    Workspace             ws_;
};

// Checks a layer's hand-written backward against finite differences (central, Richardson-
// extrapolated) of loss = <r, y> for a random r: dx and every parameter gradient.
//   max_rel_error  directional derivatives over each whole tensor (along sign(grad) and a
//                  random +-1 direction, best of steps eps/3, eps, 3 eps): the pass criterion,
//                  robust to float32 noise; a wrong backward is wrong at every step.
//   entry_rel_error sampled single entries (up to `samples` per tensor): a diagnostic; tiny
//                  entries are compared against 1% of the tensor's gradient scale.
struct GradCheck {
    double      max_rel_error = 0;
    std::string worst;
    double      entry_rel_error = 0;
    std::string entry_worst;
};
GradCheck gradcheck(Layer& layer, const Tensor& x, int samples = 64, float eps = 1e-2F);

}  // namespace ml
