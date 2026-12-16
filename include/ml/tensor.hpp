#pragma once
// Tensors and the step workspace.
//
// A Tensor is a view: shape + dtype + offset into a shared Storage. Copying a Tensor copies
// the handle, never the data. Host access (f32(), data<T>()) is only valid on CPU tensors.

#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "ml/base.hpp"

namespace ml {

// Up to 4 dims, row-major.
class Shape {
public:
    static constexpr int kMaxRank = 4;

    Shape() = default;
    Shape(std::initializer_list<std::int64_t> dims);
    explicit Shape(std::span<const std::int64_t> dims);

    int          rank() const { return rank_; }
    std::int64_t operator[](int i) const { return dims_[static_cast<std::size_t>(i)]; }
    std::int64_t numel() const;
    std::int64_t rows() const { return rank_ == 0 ? 1 : dims_[0]; }  // samples (datasets)
    std::int64_t cols() const;  // numel / rows: one sample's size
    // Feature view used by ops: [..., n] is a matrix [outer, inner], inner = the last dim.
    // A sequence batch [B, T, d] is [B * T, d] for every row-wise kernel.
    std::int64_t inner() const {
        return rank_ == 0 ? 1 : dims_[static_cast<std::size_t>(rank_ - 1)];
    }
    std::int64_t outer() const;
    Shape        with_last(std::int64_t n) const;  // same leading dims, last dim n
    Shape        append(std::int64_t n) const;     // one more trailing dim
    std::string  str() const;                      // "[256, 32]"
    bool         operator==(const Shape&) const = default;

private:
    std::array<std::int64_t, kMaxRank> dims_{};
    int                                rank_ = 0;
};

// One device allocation. CPU memory is 64-byte aligned (AVX-512 loads).
struct Storage {
    Device        device;
    std::size_t   bytes = 0;
    std::byte*    data  = nullptr;  // host pointer (CPU) or zero-copy arena pointer (iGPU)
    std::uint32_t arena = 0;        // iGPU: byte offset into the arena

    static std::shared_ptr<Storage> allocate(std::size_t bytes, Device d);
    void shrink(std::size_t keep);  // iGPU: gives all but the first `keep` bytes back to the arena
    Storage() = default;
    ~Storage();
    Storage(const Storage&)            = delete;
    Storage& operator=(const Storage&) = delete;
};

class Tensor {
public:
    Tensor() = default;
    Tensor(std::shared_ptr<Storage> s, std::size_t offset, Shape shape, DType t);

    static Tensor empty(const Shape& s, DType t = DType::F32, Device d = Device::cpu());
    static Tensor zeros(const Shape& s, DType t = DType::F32, Device d = Device::cpu());
    static Tensor from(std::span<const float> values, const Shape& s);  // CPU, F32

    bool         defined() const { return storage_ != nullptr; }
    const Shape& shape() const { return shape_; }
    DType        dtype() const { return dtype_; }
    Device       device() const;
    std::int64_t numel() const { return shape_.numel(); }
    std::int64_t rows() const { return shape_.rows(); }
    std::int64_t cols() const { return shape_.cols(); }
    std::size_t  bytes() const { return static_cast<std::size_t>(numel()) * dtype_size(dtype_); }

    // Host pointers. On the iGPU (zero-copy memory) they first wait for queued GPU work, so
    // reads see finished results and writes do not race kernels.
    float*              f32();
    const float*        f32() const;
    std::int32_t*       i32();
    const std::int32_t* i32() const;
    std::byte*          raw();
    const std::byte*    raw() const;

    Tensor view(const Shape& s) const;                              // same data, new shape
    Tensor slice_rows(std::int64_t begin, std::int64_t end) const;  // view of rows [begin, end)
    Tensor clone() const;                                           // deep copy, same device
    Tensor to(Device d) const;                // copy to another device (this if already there)
    std::uint32_t      arena_offset() const;  // iGPU: byte offset into the arena
    std::vector<float> to_vector() const;     // F32 -> host vector

private:
    std::shared_ptr<Storage> storage_;
    std::size_t              offset_ = 0;  // bytes
    Shape                    shape_;
    DType                    dtype_ = DType::F32;
};

// Bump allocator for the activations of one step. take() hands out views; reset() at the
// start of the next step rewinds. Grows by itself during the first steps, then settles into
// one block of the peak size: no allocation in steady state, no size to configure.
class Workspace {
public:
    explicit Workspace(Device d = Device::cpu());
    Tensor      take(const Shape& s, DType t = DType::F32);
    Tensor      zeros(const Shape& s, DType t = DType::F32);
    void        reset();
    std::size_t peak() const { return peak_; }
    Device      device() const { return device_; }

    // Everything taken after mark() is given back by rewind(mark): for temporaries of a part of
    // a step (one layer's backward) that nothing reads afterwards. Queued kernels that still
    // read them run before the ones that reuse the memory (in-order queue).
    struct Mark {
        std::size_t block = 0, used = 0, step = 0;
    };
    Mark mark() const { return {cur_, used_, step_}; }
    void rewind(const Mark& m);

private:
    Device                                device_;
    std::vector<std::shared_ptr<Storage>> blocks_;
    std::vector<std::size_t>              high_;      // the most each block has held
    std::size_t                           cur_  = 0;  // the block takes come from
    std::size_t                           used_ = 0;  // in that block
    std::size_t                           step_ = 0;  // this step, all blocks
    std::size_t                           peak_ = 0;
};

}  // namespace ml
