#pragma once
// Batches and datasets.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ml/tensor.hpp"

namespace ml {

// Named tensors fed to a step. Lookup is a linear scan over a handful of names.
class Batch {
public:
    Batch&        set(const std::string& name, Tensor t);
    const Tensor& get(const std::string& name) const;  // fails with the available names
    const Tensor* find(const std::string& name) const;
    std::int64_t  rows() const;  // leading dim of the first tensor
    const std::vector<std::pair<std::string, Tensor>>& items() const { return items_; }

private:
    std::vector<std::pair<std::string, Tensor>> items_;
};

// A data source for fit / evaluate. next() may reuse its buffers: a batch is valid until
// the next call.
class Dataset {
public:
    virtual ~Dataset()                     = default;
    virtual std::int64_t steps_per_epoch() = 0;
    virtual Batch        next()            = 0;
    virtual void         on_epoch_end() {}  // e.g. reshuffle
};

// In-memory arrays: rows of every named tensor are sampled together. Shuffles each epoch.
// The last partial batch is dropped (fixed shapes, no per-step allocation).
class ArrayDataset final : public Dataset {
public:
    ArrayDataset(
        std::vector<std::pair<std::string, Tensor>> arrays,
        int                                         batch,
        bool                                        shuffle,
        std::uint64_t                               seed = 1
    );
    std::int64_t steps_per_epoch() override;
    Batch        next() override;
    void         on_epoch_end() override;
    std::int64_t size() const { return n_; }

private:
    std::vector<std::pair<std::string, Tensor>> arrays_;
    std::vector<Tensor>                         buffers_;
    std::vector<std::int64_t>                   order_;
    std::int64_t                                n_ = 0, cursor_ = 0;
    int                                         batch_;
    bool                                        shuffle_;
    Rng                                         rng_;
};

}  // namespace ml
