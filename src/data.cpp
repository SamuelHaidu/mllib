#include "ml/data.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace ml {

Batch& Batch::set(const std::string& name, Tensor t) {
    for (auto& [n, x] : items_) {
        if (n == name) {
            x = std::move(t);
            return *this;
        }
    }
    items_.emplace_back(name, std::move(t));
    return *this;
}

const Tensor* Batch::find(const std::string& name) const {
    for (const auto& [n, x] : items_) {
        if (n == name) {
            return &x;
        }
    }
    return nullptr;
}

const Tensor& Batch::get(const std::string& name) const {
    if (const Tensor* t = find(name)) {
        return *t;
    }
    std::string names;
    for (const auto& [n, x] : items_) {
        names += (names.empty() ? "" : ", ") + n;
    }
    fail("batch has no '" + name + "' (has: " + names + ")");
}

std::int64_t Batch::rows() const {
    return items_.empty() ? 0 : items_.front().second.rows();
}

ArrayDataset::ArrayDataset(
    std::vector<std::pair<std::string, Tensor>> arrays, int batch, bool shuffle, std::uint64_t seed
)
    : arrays_(std::move(arrays)),
      batch_(batch),
      shuffle_(shuffle),
      rng_(seed) {
    ML_CHECK(!arrays_.empty(), "ArrayDataset: no arrays");
    ML_CHECK(batch_ > 0, "ArrayDataset: batch must be > 0");
    n_ = arrays_.front().second.rows();
    for (const auto& [name, t] : arrays_) {
        ML_CHECK(
            t.rows() == n_,
            "ArrayDataset: '" + name + "' has " + std::to_string(t.rows()) + " rows, expected "
                + std::to_string(n_)
        );
        std::int64_t dims[Shape::kMaxRank];
        for (int i = 0; i < t.shape().rank(); ++i) {
            dims[i] = t.shape()[i];
        }
        dims[0] = batch_;
        buffers_.push_back(Tensor::empty(
            Shape(std::span<const std::int64_t>(dims, static_cast<std::size_t>(t.shape().rank()))),
            t.dtype(),
            t.device()
        ));
    }
    ML_CHECK(n_ >= batch_, "ArrayDataset: fewer rows than one batch");
    order_.resize(static_cast<std::size_t>(n_));
    std::iota(order_.begin(), order_.end(), 0);
    on_epoch_end();
}

std::int64_t ArrayDataset::steps_per_epoch() {
    return n_ / batch_;
}

void ArrayDataset::on_epoch_end() {
    cursor_ = 0;
    if (shuffle_) {
        for (std::size_t i = order_.size(); i > 1; --i) {
            std::swap(order_[i - 1], order_[static_cast<std::size_t>(rng_.below(i))]);
        }
    }
}

Batch ArrayDataset::next() {
    if (cursor_ + batch_ > n_) {
        on_epoch_end();
    }
    Batch b;
    for (std::size_t a = 0; a < arrays_.size(); ++a) {
        const Tensor&     src = arrays_[a].second;
        Tensor&           dst = buffers_[a];
        const std::size_t row = static_cast<std::size_t>(src.cols()) * dtype_size(src.dtype());
        for (int i = 0; i < batch_; ++i) {
            const auto r = static_cast<std::size_t>(order_[static_cast<std::size_t>(cursor_ + i)]);
            std::memcpy(dst.raw() + static_cast<std::size_t>(i) * row, src.raw() + r * row, row);
        }
        b.set(arrays_[a].first, dst);
    }
    cursor_ += batch_;
    return b;
}

}  // namespace ml
