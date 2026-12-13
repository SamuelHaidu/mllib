#pragma once
// Logs and Keras-style callbacks.

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ml {

class Model;

// Ordered (name, value) pairs. A handful of entries: linear lookup, no maps.
class Logs {
public:
    void   set(const std::string& name, double v);
    double get(const std::string& name, double fallback = 0) const;
    bool   has(const std::string& name) const;
    const std::vector<std::pair<std::string, double>>& items() const { return items_; }

private:
    std::vector<std::pair<std::string, double>> items_;
};

struct FitInfo {
    int          epochs          = 1;
    int          initial_epoch   = 0;
    std::int64_t steps_per_epoch = 0;
};

class Callback {
public:
    virtual ~Callback() = default;
    virtual void on_train_begin(Model& /*m*/, const FitInfo& /*info*/) {}
    virtual void on_epoch_begin(Model& /*m*/, int /*epoch*/) {}
    // logs: this step's own values (loss, metrics, "lr", "grad_norm")
    virtual void on_batch_end(Model& /*m*/, std::int64_t /*batch*/, const Logs& /*logs*/) {}
    // logs: epoch means, "val_*" metrics, "time"
    virtual void on_epoch_end(Model& /*m*/, int /*epoch*/, const Logs& /*logs*/) {}
    virtual void on_train_end(Model& /*m*/) {}
};

// Epoch 3/10
// 120/200 [==========>.........] - ETA 1s - 4.1ms/step - loss: 0.4132 - acc: 0.9102
// While running: the last step's values, or with ema > 0 an exponential moving average
// (bias-corrected, e.g. 0.98) of every metric except lr, for noisy or slow runs. The final
// line of an epoch: epoch means and validation metrics. Redrawn in place on a terminal (at most
// 10 times per second); one line per epoch otherwise.
class ProgressBar final : public Callback {
public:
    explicit ProgressBar(int width = 30, double ema = 0);
    void on_train_begin(Model& m, const FitInfo& info) override;
    void on_epoch_begin(Model& m, int epoch) override;
    void on_batch_end(Model& m, std::int64_t batch, const Logs& logs) override;
    void on_epoch_end(Model& m, int epoch, const Logs& logs) override;

private:
    void draw(std::int64_t done, const Logs& logs, bool final);

    int          width_;
    double       ema_;
    Logs         avg_;  // EMA state (unnormalized)
    std::int64_t seen_ = 0;
    FitInfo      info_;
    bool         tty_ = false;
    double       t0_ = 0, last_draw_ = -1;
};

// One CSV row per epoch: epoch, then every log key (header from the first row). Appends on
// resume.
class CsvLogger final : public Callback {
public:
    explicit CsvLogger(std::string path);
    void on_epoch_end(Model& m, int epoch, const Logs& logs) override;

private:
    std::string path_;
};

// Saves the full state (weights + Adam moments + step + epoch) every `every` epochs:
// {dir}/{subdir}/epoch_{N}.safetensors (the last `keep` kept) and {dir}/last.safetensors (the
// resume point).
class ModelCheckpoint final : public Callback {
public:
    explicit ModelCheckpoint(
        std::string dir, int every = 1, int keep = 3, std::string subdir = "checkpoints"
    );
    void on_epoch_end(Model& m, int epoch, const Logs& logs) override;

private:
    std::string dir_, subdir_;
    int         every_, keep_;
};

}  // namespace ml
