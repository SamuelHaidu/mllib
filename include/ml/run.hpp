#pragma once
// A run directory: everything about one training run in one place.
//
//   runs/<name>/config.toml        the resolved config (written at start)
//   runs/<name>/log.csv            one row per epoch
//   runs/<name>/last.safetensors   full state, for resume
//   runs/<name>/checkpoints/epoch_N.safetensors   full state per epoch (last 3 kept)
//
// Starting a run whose directory already has last.safetensors resumes it.

#include <memory>
#include <string>
#include <vector>

#include "ml/callbacks.hpp"
#include "ml/config.hpp"

namespace ml {

class Model;

class Run {
public:
    Run(std::string dir, const Config& cfg);

    const std::string& dir() const { return dir_; }
    std::string        path(const std::string& file) const;
    bool               resuming() const;

    // Loads last.safetensors into a compiled model if it exists. Returns true if it did.
    bool resume(Model& m) const;

    // ProgressBar(ema) + CsvLogger(log.csv) + ModelCheckpoint(dir, every). ema > 0 smooths the
    // live metrics of the progress bar (e.g. 0.98); 0 shows each step's values.
    std::vector<std::shared_ptr<Callback>> callbacks(int checkpoint_every = 1, double ema = 0)
        const;

private:
    std::string dir_;
};

}  // namespace ml
