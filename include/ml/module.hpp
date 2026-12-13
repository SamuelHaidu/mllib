#pragma once
// Parameters, modules and layers. No autograd: every layer writes forward() and backward()
// by hand, saves what its backward needs, and ADDS into its parameters' grads. A parameter
// declares its manifold so the optimizer knows whether to take a Euclidean step or a
// Riemannian step on the unit sphere.

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ml/tensor.hpp"

namespace ml {

enum class Manifold : std::uint8_t {
    Euclidean,   // plain tensor
    SphereRows,  // every row has unit L2 norm (embeddings)
    SphereCols,  // every column has unit L2 norm (projection matrices)
};

struct Init {
    enum Kind : std::uint8_t { Zeros, Constant, Normal, Sphere, Linspace } kind = Normal;
    float value = 0;  // Constant value, Normal std, or Linspace start
    float end   = 0;  // Linspace end (element i of n: value + (end - value) i / (n - 1))

    static Init zeros() { return {Zeros, 0}; }
    static Init constant(float v) { return {Constant, v}; }
    static Init normal(float std) { return {Normal, std}; }
    static Init sphere() { return {Sphere, 0}; }  // random unit rows / cols per the manifold
    static Init linspace(float a, float b) { return {Linspace, a, b}; }
};

struct Parameter {
    std::string name;  // full dotted path, e.g. "dense.weight" (set by Module::parameters)
    Shape       shape;
    Init        init;
    Manifold    manifold  = Manifold::Euclidean;
    bool        trainable = true;
    bool        decay     = false;  // AdamW weight decay applies
    Tensor      value;
    Tensor      grad;
};

// What a forward / backward call needs besides its tensors.
struct Context {
    Workspace* ws       = nullptr;
    bool       training = false;  // forward saves activations for backward
};

class Module {
public:
    Module()                         = default;
    virtual ~Module()                = default;
    Module(const Module&)            = delete;
    Module& operator=(const Module&) = delete;

    virtual std::string type() const = 0;

    std::vector<Parameter*> parameters();  // recursive, registration order, full names
    std::int64_t            num_parameters();
    void                    to(Device d, std::uint64_t seed);  // allocate + initialize
    void                    zero_grad();
    void                    summary(std::FILE* out = stdout);  // Keras-style table
    // Dotted path from the root ("blocks.0.attn"), set by parameters() / compile(). Profiler
    // scopes use it; empty for the root.
    const std::string& path() const { return path_; }

protected:
    Parameter& add_param(
        const std::string& name,
        Shape              shape,
        Init               init,
        Manifold           m     = Manifold::Euclidean,
        bool               decay = false
    );

    template <class M, class... Args>
    M& add_module(const std::string& name, Args&&... args) {
        auto m   = std::make_unique<M>(std::forward<Args>(args)...);
        M&   ref = *m;
        children_.emplace_back(name, std::move(m));
        return ref;
    }

private:
    void collect(const std::string& prefix, std::vector<Parameter*>& out);
    void describe(const std::string& prefix, int depth, std::FILE* out);

    std::vector<std::pair<std::string, std::unique_ptr<Parameter>>> params_;
    std::vector<std::pair<std::string, std::unique_ptr<Module>>>    children_;
    std::string                                                     path_;
};

// Single-input layer. forward() writes y (preallocated, shape = output_shape) and, when
// ctx.training, keeps what backward() needs (handles to x / y; workspace tensors stay valid
// until the next reset). backward() writes dx (skipped if dx is empty) and adds into grads.
class Layer : public Module {
public:
    virtual Shape output_shape(const Shape& in) const                  = 0;
    virtual void  forward(const Tensor& x, Tensor& y, Context& ctx)    = 0;
    virtual void  backward(const Tensor& dy, Tensor& dx, Context& ctx) = 0;

    // Convenience: allocates y from the workspace.
    Tensor operator()(const Tensor& x, Context& ctx);
};

}  // namespace ml
