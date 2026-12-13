#include "ml/module.hpp"

#include <cstdio>
#include <cstring>

#include "ml/kernels/cpu.hpp"
#include "ml/ops.hpp"

namespace ml {

Parameter& Module::add_param(
    const std::string& name, Shape shape, Init init, Manifold m, bool decay
) {
    auto p         = std::make_unique<Parameter>();
    p->name        = name;
    p->shape       = shape;
    p->init        = init;
    p->manifold    = m;
    p->decay       = decay;
    Parameter& ref = *p;
    params_.emplace_back(name, std::move(p));
    return ref;
}

void Module::collect(const std::string& prefix, std::vector<Parameter*>& out) {
    for (auto& [local, p] : params_) {
        p->name = prefix + local;
        out.push_back(p.get());
    }
    for (auto& [local, child] : children_) {
        child->path_ = prefix + local;
        child->collect(prefix + local + ".", out);
    }
}

std::vector<Parameter*> Module::parameters() {
    std::vector<Parameter*> out;
    collect("", out);
    return out;
}

std::int64_t Module::num_parameters() {
    std::int64_t n = 0;
    for (const Parameter* p : parameters()) {
        n += p->shape.numel();
    }
    return n;
}

void Module::to(Device d, std::uint64_t seed) {
    Rng rng(seed);
    for (Parameter* p : parameters()) {
        Tensor             host = Tensor::zeros(p->shape);
        float*             w    = host.f32();
        const std::int64_t n    = host.numel();
        switch (p->init.kind) {
            case Init::Zeros:
                break;
            case Init::Constant:
                cpu::fill(w, n, p->init.value);
                break;
            case Init::Linspace:
                for (std::int64_t i = 0; i < n; ++i) {
                    const float f = n > 1 ? static_cast<float>(i) / static_cast<float>(n - 1) : 0;
                    w[i]          = p->init.value + ((p->init.end - p->init.value) * f);
                }
                break;
            case Init::Normal:
            case Init::Sphere:
                for (std::int64_t i = 0; i < n; ++i) {
                    w[i] = static_cast<float>(rng.normal())
                           * (p->init.kind == Init::Normal ? p->init.value : 1.0F);
                }
                break;
        }
        if (p->manifold != Manifold::Euclidean) {
            cpu::sphere_normalize(
                w,
                static_cast<int>(host.shape().outer()),
                static_cast<int>(host.shape().inner()),
                p->manifold == Manifold::SphereCols
            );
        }
        p->value = host.to(d);
        p->grad  = Tensor::zeros(p->shape, DType::F32, d);
    }
}

void Module::zero_grad() {
    for (Parameter* p : parameters()) {
        if (p->grad.defined()) {
            ops::fill(p->grad, 0);
        }
    }
}

void Module::describe(const std::string& prefix, int depth, std::FILE* out) {
    for (auto& [local, child] : children_) {
        std::int64_t n = 0;
        for (const Parameter* p : child->parameters()) {
            n += p->shape.numel();
        }
        std::fprintf(
            out,
            " %*s%-*s %-14s %12lld\n",
            2 * depth,
            "",
            30 - 2 * depth,
            (prefix + local).c_str(),
            child->type().c_str(),
            static_cast<long long>(n)
        );
        for (auto& [pname, p] : child->params_) {
            std::fprintf(
                out,
                " %*s  %-*s %-14s %12lld\n",
                2 * depth,
                "",
                28 - 2 * depth,
                pname.c_str(),
                p->shape.str().c_str(),
                static_cast<long long>(p->shape.numel())
            );
        }
        child->describe(prefix + local + ".", depth + 1, out);
    }
}

void Module::summary(std::FILE* out) {
    const std::string rule(60, '-');
    std::fprintf(
        out,
        "%s\n %-30s %-14s %12s\n%s\n",
        rule.c_str(),
        "module / parameter",
        "type / shape",
        "params",
        rule.c_str()
    );
    describe("", 0, out);
    std::fprintf(
        out,
        "%s\n total params: %lld\n%s\n",
        rule.c_str(),
        static_cast<long long>(num_parameters()),
        rule.c_str()
    );
}

Tensor Layer::operator()(const Tensor& x, Context& ctx) {
    ML_CHECK(ctx.ws != nullptr, "Layer call needs a workspace in the context");
    Tensor y = ctx.ws->take(output_shape(x.shape()));
    forward(x, y, ctx);
    return y;
}

}  // namespace ml
