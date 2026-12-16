#include "ml/tensor.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

#include "igpu/backend.hpp"
#include "ml/ops.hpp"

namespace ml {

// ---- Shape ---------------------------------------------------------------------------------

Shape::Shape(std::initializer_list<std::int64_t> dims)
    : Shape(std::span<const std::int64_t>(dims.begin(), dims.size())) {
}

Shape::Shape(std::span<const std::int64_t> dims) {
    ML_CHECK(dims.size() <= kMaxRank, "rank > 4");
    for (std::int64_t d : dims) {
        ML_CHECK(d >= 0, "negative dimension");
        dims_[static_cast<std::size_t>(rank_++)] = d;
    }
}

std::int64_t Shape::numel() const {
    std::int64_t n = 1;
    for (int i = 0; i < rank_; ++i) {
        n *= dims_[static_cast<std::size_t>(i)];
    }
    return n;
}

std::int64_t Shape::cols() const {
    const std::int64_t r = rows();
    return r == 0 ? 0 : numel() / r;
}

std::int64_t Shape::outer() const {
    const std::int64_t i = inner();
    return i == 0 ? 0 : numel() / i;
}

Shape Shape::with_last(std::int64_t n) const {
    ML_CHECK(rank_ > 0, "with_last on a scalar shape");
    Shape s                                      = *this;
    s.dims_[static_cast<std::size_t>(rank_ - 1)] = n;
    return s;
}

Shape Shape::append(std::int64_t n) const {
    ML_CHECK(rank_ < kMaxRank, "append: rank > 4");
    Shape s                                      = *this;
    s.dims_[static_cast<std::size_t>(s.rank_++)] = n;
    return s;
}

std::string Shape::str() const {
    std::string s = "[";
    for (int i = 0; i < rank_; ++i) {
        s += (i ? ", " : "") + std::to_string(dims_[static_cast<std::size_t>(i)]);
    }
    return s + "]";
}

// ---- Storage -------------------------------------------------------------------------------

namespace {
constexpr std::align_val_t kAlignment{64};  // a cache line, and the widest vector register
}

std::shared_ptr<Storage> Storage::allocate(std::size_t bytes, Device d) {
    auto s = std::make_shared<Storage>();
    if (d.kind == DeviceKind::IGpu) {
        s->device = d;
        s->bytes  = bytes;
        s->arena  = igpu::allocate(bytes);
        s->data   = igpu::base() + s->arena;
        return s;
    }

    const std::size_t rounded = std::max<std::size_t>(64, (bytes + 63) / 64 * 64);
    s->device                 = d;
    s->bytes                  = bytes;
    s->data = static_cast<std::byte*>(::operator new(rounded, kAlignment, std::nothrow));
    ML_CHECK(s->data != nullptr, "out of memory allocating " + std::to_string(bytes) + " bytes");
    return s;
}

void Storage::shrink(std::size_t keep) {
    if (device.kind == DeviceKind::IGpu && keep < bytes) {
        igpu::shrink(arena, keep);
        bytes = keep;
    }
}

Storage::~Storage() {
    if (device.kind == DeviceKind::IGpu) {
        igpu::release(arena);
        return;
    }
    ::operator delete(data, kAlignment);
}

// ---- Tensor --------------------------------------------------------------------------------

Tensor::Tensor(std::shared_ptr<Storage> s, std::size_t offset, Shape shape, DType t)
    : storage_(std::move(s)),
      offset_(offset),
      shape_(shape),
      dtype_(t) {
    ML_CHECK(offset_ + bytes() <= storage_->bytes, "tensor view out of storage bounds");
}

Tensor Tensor::empty(const Shape& s, DType t, Device d) {
    const std::size_t bytes = static_cast<std::size_t>(s.numel()) * dtype_size(t);
    return {Storage::allocate(bytes, d), 0, s, t};
}

Tensor Tensor::zeros(const Shape& s, DType t, Device d) {
    Tensor x = empty(s, t, d);
    if (d.kind == DeviceKind::IGpu && dtype_size(t) == 4) {
        ops::fill(x, 0.0F);  // on the GPU queue, no host sync
        return x;
    }
    std::memset(x.raw(), 0, x.bytes());
    return x;
}

Tensor Tensor::from(std::span<const float> values, const Shape& s) {
    ML_CHECK(static_cast<std::int64_t>(values.size()) == s.numel(), "Tensor::from: size mismatch");
    Tensor x = empty(s);
    std::memcpy(x.raw(), values.data(), x.bytes());
    return x;
}

Device Tensor::device() const {
    return storage_ ? storage_->device : Device::cpu();
}

std::byte* Tensor::raw() {
    ML_CHECK(defined(), "undefined tensor");
    if (storage_->device.kind == DeviceKind::IGpu) {
        igpu::sync();  // zero-copy memory: wait until queued kernels are done with it
    }
    return storage_->data + offset_;
}
const std::byte* Tensor::raw() const {
    return const_cast<Tensor*>(this)->raw();
}

float* Tensor::f32() {
    ML_CHECK(dtype_ == DType::F32, std::string("f32() on a ") + dtype_name(dtype_) + " tensor");
    return reinterpret_cast<float*>(raw());
}
const float* Tensor::f32() const {
    return const_cast<Tensor*>(this)->f32();
}

std::int32_t* Tensor::i32() {
    ML_CHECK(dtype_ == DType::I32, std::string("i32() on a ") + dtype_name(dtype_) + " tensor");
    return reinterpret_cast<std::int32_t*>(raw());
}
const std::int32_t* Tensor::i32() const {
    return const_cast<Tensor*>(this)->i32();
}

Tensor Tensor::view(const Shape& s) const {
    ML_CHECK(s.numel() == numel(), "view " + s.str() + " of " + shape_.str());
    return {storage_, offset_, s, dtype_};
}

Tensor Tensor::slice_rows(std::int64_t begin, std::int64_t end) const {
    ML_CHECK(0 <= begin && begin <= end && end <= rows(), "slice_rows out of range");
    std::array<std::int64_t, Shape::kMaxRank> d{};
    for (int i = 0; i < shape_.rank(); ++i) {
        d[static_cast<std::size_t>(i)] = shape_[i];
    }
    d[0]                       = end - begin;
    const std::size_t row_size = static_cast<std::size_t>(cols()) * dtype_size(dtype_);
    return {
        storage_,
        offset_ + static_cast<std::size_t>(begin) * row_size,
        Shape(std::span<const std::int64_t>(d.data(), static_cast<std::size_t>(shape_.rank()))),
        dtype_
    };
}

Tensor Tensor::clone() const {
    Tensor c = empty(shape_, dtype_, device());
    ops::copy(*this, c);
    return c;
}

Tensor Tensor::to(Device d) const {
    if (device() == d) {
        return *this;
    }
    Tensor c = empty(shape_, dtype_, d);
    ops::copy(*this, c);
    return c;
}

std::uint32_t Tensor::arena_offset() const {
    ML_CHECK(defined() && device().kind == DeviceKind::IGpu, "arena_offset of a non-iGPU tensor");
    return storage_->arena + static_cast<std::uint32_t>(offset_);
}

std::vector<float> Tensor::to_vector() const {
    const float* p = f32();
    return {p, p + numel()};
}

// ---- Workspace -----------------------------------------------------------------------------

Workspace::Workspace(Device d) : device_(d) {
}

Tensor Workspace::take(const Shape& s, DType t) {
    const std::size_t need = (static_cast<std::size_t>(s.numel()) * dtype_size(t) + 63) / 64 * 64;
    while (cur_ < blocks_.size() && used_ + need > blocks_[cur_]->bytes) {  // the next block
        ++cur_;
        used_ = 0;
    }
    if (cur_ == blocks_.size()) {
        // New block: at least 1 MiB, doubling up to 64 MiB (a batch a little larger than the ones
        // before must not need twice the memory).
        constexpr std::size_t kMiB = std::size_t{1} << 20;
        const std::size_t     prev = blocks_.empty() ? 0 : blocks_.back()->bytes;
        blocks_.push_back(
            Storage::allocate(std::max({need, std::min(prev * 2, 64 * kMiB), kMiB}), device_)
        );
        high_.push_back(0);
        used_ = 0;
    }
    Tensor x(blocks_[cur_], used_, s, t);
    used_ += need;
    high_[cur_] = std::max(high_[cur_], used_);
    step_ += need;
    peak_ = std::max(peak_, step_);
    return x;
}

void Workspace::rewind(const Mark& m) {
    cur_  = m.block;
    used_ = m.used;
    step_ = m.step;
}

Tensor Workspace::zeros(const Shape& s, DType t) {
    Tensor x = take(s, t);
    if (device_.kind == DeviceKind::IGpu && dtype_size(t) == 4) {
        ops::fill(x, 0.0F);
        return x;
    }
    std::memset(x.raw(), 0, x.bytes());
    return x;
}

void Workspace::reset() {
    // Several blocks become one of the peak size (and 1/8 spare for larger batches) only when no
    // tensor still uses them: replacing blocks that layers still hold would need both at once.
    // Otherwise the blocks are taken again from the first.
    const bool unused = std::all_of(blocks_.begin(), blocks_.end(), [](const auto& b) {
        return b.use_count() == 1;
    });
    if (blocks_.size() > 1 && unused) {
        blocks_.clear();
        blocks_.push_back(Storage::allocate((peak_ + (peak_ / 8) + 63) / 64 * 64, device_));
        high_.assign(1, 0);
    } else if (blocks_.size() > 1) {
        // The ends of blocks that no take reached (a take that did not fit went on to the next
        // block) go back to the arena: the same takes land in the same places next step.
        for (std::size_t i = 0; i < blocks_.size(); ++i) {
            blocks_[i]->shrink(std::max<std::size_t>(high_[i], 64));
        }
    }
    cur_  = 0;
    used_ = 0;
    step_ = 0;
}

}  // namespace ml
