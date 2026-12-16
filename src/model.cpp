#include "ml/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "ml/callbacks.hpp"
#include "ml/io.hpp"
#include "ml/ops.hpp"
#include "ml/profile.hpp"

namespace ml {

namespace {

// Running means of every logged value over an epoch.
class Means {
public:
    void add(const Logs& l) {
        for (const auto& [k, v] : l.items()) {
            sums_.set(k, sums_.get(k) + v);
        }
        ++n_;
    }
    Logs mean() const {
        Logs out;
        for (const auto& [k, v] : sums_.items()) {
            out.set(k, n_ ? v / static_cast<double>(n_) : 0);
        }
        return out;
    }

private:
    Logs         sums_;
    std::int64_t n_ = 0;
};

std::string fmt_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.9g", v);  // round-trips a float exactly
    return buf;
}

}  // namespace

Model::Model(std::string name) : name_(std::move(name)) {
}
Model::~Model() = default;

Logs Model::test_step(const Batch& /*b*/, Context& /*ctx*/) {
    fail(name_ + ": override test_step() to use evaluate() / validation");
}
Batch Model::predict_step(const Batch& /*b*/, Context& /*ctx*/) {
    fail(name_ + ": override predict_step() to use predict_on_batch()");
}

void Model::compile(CompileOptions o) {
    device_ = o.device;
    ws_     = Workspace(o.device);
    to(o.device, o.seed);
    opt_ = std::move(o.optimizer);
    if (opt_) {
        opt_->bind(parameters());
    }
    compiled_ = true;
}

std::int64_t Model::step() const {
    return opt_ ? opt_->steps() : 0;
}

namespace {
// Batch tensors that are not on the model's device are copied into the step workspace.
Batch to_device(const Batch& b, Workspace& ws, Device d) {
    Batch out;
    for (const auto& [name, t] : b.items()) {
        if (t.device() == d) {
            out.set(name, t);
            continue;
        }
        Tensor x = ws.take(t.shape(), t.dtype());
        ops::copy(t, x);
        out.set(name, x);
    }
    return out;
}
}  // namespace

Logs Model::train_on_batch(const Batch& b) {
    Logs        logs = accumulate_on_batch(b);
    const float lr   = opt_->lr();
    logs.set("lr", lr);
    logs.set("grad_norm", apply_gradients());
    return logs;
}

Logs Model::accumulate_on_batch(const Batch& b) {
    ML_CHECK(compiled_ && opt_, name_ + ": compile() with an optimizer before training");
    ws_.reset();
    Context ctx{&ws_, true};
    ML_PROF_SCOPE("train_step");
    return train_step(to_device(b, ws_, device_), ctx);
}

float Model::apply_gradients() {
    ML_CHECK(compiled_ && opt_, name_ + ": compile() with an optimizer before training");
    ML_PROF_SCOPE("optimizer");
    return opt_->step();  // clips, steps, zeroes grads
}

Logs Model::test_on_batch(const Batch& b) {
    ML_CHECK(compiled_, name_ + ": compile() first");
    ws_.reset();
    Context ctx{&ws_, false};
    ML_PROF_SCOPE("test_step");
    return test_step(to_device(b, ws_, device_), ctx);
}

Batch Model::predict_on_batch(const Batch& b) {
    ML_CHECK(compiled_, name_ + ": compile() first");
    ws_.reset();
    Context ctx{&ws_, false};
    return predict_step(to_device(b, ws_, device_), ctx);
}

Logs Model::evaluate(Dataset& data, std::int64_t steps) {
    const std::int64_t n = steps > 0 ? steps : data.steps_per_epoch();
    Means              m;
    for (std::int64_t i = 0; i < n; ++i) {
        m.add(test_on_batch(data.next()));
    }
    data.on_epoch_end();
    return m.mean();
}

History Model::fit(Dataset& train, FitOptions o) {
    if (o.callbacks.empty()) {
        o.callbacks.push_back(std::make_shared<ProgressBar>());
    }
    FitInfo info;
    info.epochs          = o.epochs;
    info.initial_epoch   = epoch_;
    info.steps_per_epoch = o.steps_per_epoch > 0 ? o.steps_per_epoch : train.steps_per_epoch();
    stop_training        = false;
    for (auto& c : o.callbacks) {
        c->on_train_begin(*this, info);
    }
    History h;
    for (int e = epoch_; e < o.epochs && !stop_training; ++e) {
        for (auto& c : o.callbacks) {
            c->on_epoch_begin(*this, e);
        }
        const double t0 = monotonic_seconds();
        Means        m;
        double       last_lr = 0;
        for (std::int64_t i = 0; i < info.steps_per_epoch; ++i) {
            Batch batch;
            {
                ML_PROF_SCOPE("data");
                batch = train.next();
            }
            const Logs l = train_on_batch(batch);
            m.add(l);
            last_lr = l.get("lr");
            for (auto& c : o.callbacks) {
                c->on_batch_end(*this, i, l);  // this step's own values
            }
        }
        train.on_epoch_end();
        Logs logs = m.mean();
        logs.set("lr", last_lr);
        if (o.validation != nullptr) {
            const Logs val = evaluate(*o.validation, o.validation_steps);
            for (const auto& [k, v] : val.items()) {
                logs.set("val_" + k, v);
            }
        }
        logs.set("time", monotonic_seconds() - t0);
        epoch_ = e + 1;  // before callbacks: a checkpoint saved now resumes at the next epoch
        for (auto& c : o.callbacks) {
            c->on_epoch_end(*this, e, logs);
        }
        h.epochs.push_back(logs);
    }
    for (auto& c : o.callbacks) {
        c->on_train_end(*this);
    }
    return h;
}

// ---- checkpoints -----------------------------------------------------------------------------

namespace {

void put_weights(Model& m, TensorFile& f) {
    for (const Parameter* p : m.parameters()) {
        f.tensors.emplace_back(p->name, p->value);
    }
}

void get_weights(Model& m, const TensorFile& f, const std::string& path) {
    for (Parameter* p : m.parameters()) {
        const Tensor* t = f.find(p->name);
        if (t == nullptr && !p->trainable) {  // frozen state added later: keeps its init value
            std::fprintf(
                stderr,
                "warning: %s: no '%s', keeping its initial value\n",
                path.c_str(),
                p->name.c_str()
            );
            continue;
        }
        ML_CHECK(t != nullptr, path + ": missing tensor '" + p->name + "'");
        ML_CHECK(
            t->shape() == p->shape,
            path + ": '" + p->name + "' is " + t->shape().str() + ", model expects "
                + p->shape.str()
        );
        ops::copy(*t, p->value);
    }
}

}  // namespace

void Model::save_weights(const std::string& path) const {
    auto&      self = const_cast<Model&>(*this);
    TensorFile f;
    put_weights(self, f);
    f.metadata = {{"format", "mllib"}, {"model", name_}};
    save_safetensors(path, f);
}

void Model::load_weights(const std::string& path) {
    ML_CHECK(compiled_, name_ + ": compile() before load_weights()");
    get_weights(*this, load_safetensors(path), path);
}

void Model::save(const std::string& path) const {
    auto&      self = const_cast<Model&>(*this);
    TensorFile f;
    put_weights(self, f);
    f.metadata = {
        {"format", "mllib"},
        {"format_version", "1"},
        {"model", name_},
        {"epoch", std::to_string(epoch_)}
    };
    if (opt_) {
        const auto& ps = opt_->params();
        for (std::size_t i = 0; i < ps.size(); ++i) {
            f.tensors.emplace_back("optim.exp_avg." + ps[i]->name, opt_->m()[i]);
            f.tensors.emplace_back("optim.exp_avg_sq." + ps[i]->name, opt_->v()[i]);
        }
        const AdamConfig& c = opt_->config();
        f.metadata.insert(
            f.metadata.end(),
            {{"optim", "adam"},
             {"optim.step", std::to_string(opt_->steps())},
             {"optim.beta1", fmt_double(c.beta1)},
             {"optim.beta2", fmt_double(c.beta2)},
             {"optim.eps", fmt_double(c.eps)},
             {"optim.weight_decay", fmt_double(c.weight_decay)},
             {"optim.clip_norm", fmt_double(c.clip_norm)}}
        );
    }
    save_safetensors(path, f);
}

void Model::load(const std::string& path) {
    ML_CHECK(compiled_, name_ + ": compile() before load()");
    const TensorFile f = load_safetensors(path);
    if (const std::string* m = f.meta("model"); m != nullptr && *m != name_) {
        fail(path + ": checkpoint of model '" + *m + "', this is '" + name_ + "'");
    }
    get_weights(*this, f, path);
    if (const std::string* e = f.meta("epoch")) {
        epoch_ = std::stoi(*e);
    }
    if (opt_) {
        const std::string* s = f.meta("optim.step");
        ML_CHECK(s != nullptr, path + ": no optimizer state (saved with save_weights?)");
        const auto& ps = opt_->params();
        for (std::size_t i = 0; i < ps.size(); ++i) {
            const Tensor* m = f.find("optim.exp_avg." + ps[i]->name);
            const Tensor* v = f.find("optim.exp_avg_sq." + ps[i]->name);
            if (m == nullptr || v == nullptr) {  // e.g. a parameter frozen until now: moments 0
                std::fprintf(
                    stderr,
                    "warning: %s: no Adam moments for '%s', starting them at 0\n",
                    path.c_str(),
                    ps[i]->name.c_str()
                );
                continue;
            }
            ops::copy(*m, opt_->m()[i]);
            ops::copy(*v, opt_->v()[i]);
        }
        opt_->set_steps(std::stoll(*s));
    }
}

// ---- gradcheck -------------------------------------------------------------------------------

GradCheck gradcheck(Layer& layer, const Tensor& x0, int samples, float eps) {
    Workspace ws;
    Context   ctx{&ws, true};
    Tensor    x = x0.clone();
    Rng       rng(7);

    const Shape ys = layer.output_shape(x.shape());
    Tensor      r  = Tensor::empty(ys);  // loss = <r, y>
    for (std::int64_t i = 0; i < r.numel(); ++i) {
        r.f32()[i] = static_cast<float>(rng.normal());
    }
    const auto loss = [&]() {
        ws.reset();
        Context c{&ws, false};
        Tensor  y = ws.take(ys);
        layer.forward(x, y, c);
        double s = 0;
        for (std::int64_t i = 0; i < y.numel(); ++i) {
            s += static_cast<double>(r.f32()[i]) * y.f32()[i];
        }
        return s;
    };

    // analytic
    layer.zero_grad();
    Tensor y = ws.take(ys);
    layer.forward(x, y, ctx);
    const bool float_input = x.dtype() == DType::F32;  // integer inputs (ids): no dx
    Tensor     dx          = float_input ? Tensor::zeros(x.shape()) : Tensor{};
    layer.backward(r, dx, ctx);

    GradCheck out;
    // Central differences with Richardson extrapolation: D(h) has an O(h^2) error, so
    // (4 D(h/2) - D(h)) / 3 is O(h^4). A large h keeps float32 rounding small, which matters
    // for strongly curved ops (SinCos angles, RoPE phases, temperatures).
    const auto numeric = [&](const auto& set, float h) {
        const auto central = [&](float s) {
            set(s);
            const double up = loss();
            set(-s);
            const double dn = loss();
            set(0.0F);
            return (up - dn) / (2.0 * static_cast<double>(s));
        };
        return (4.0 * central(h / 2) - central(h)) / 3.0;
    };
    const auto check = [&](float* v, const float* analytic, std::int64_t n, const std::string& what
                       ) {
        const std::vector<float> keep(v, v + n);
        // 1. directional derivatives over the whole tensor (pass criterion): along sign(g),
        //    then along a random +-1 direction. Strong signal, so float32 noise stays small.
        std::vector<float> dir(static_cast<std::size_t>(n));
        for (int pass = 0; pass < 2; ++pass) {
            double expect = 0;
            for (std::int64_t i = 0; i < n; ++i) {
                const bool up = pass == 0 ? analytic[i] >= 0 : (rng.next() & 1U) != 0;
                dir[static_cast<std::size_t>(i)] = up ? 1.0F : -1.0F;
                expect += static_cast<double>(analytic[i]) * dir[static_cast<std::size_t>(i)];
            }
            double l1 = 0;
            for (std::int64_t i = 0; i < n; ++i) {
                l1 += std::fabs(static_cast<double>(analytic[i]));
            }
            // Best of three step sizes: truncation error shrinks with the step, float32 rounding
            // grows, and the balance differs between big matrices and tiny scalar tensors. A
            // wrong backward is wrong at every step size.
            double rel = 1e300;
            for (const float h : {eps / 3, eps, 3 * eps}) {
                const double num = numeric(
                    [&](float s) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            v[i] = keep[static_cast<std::size_t>(i)]
                                   + s * dir[static_cast<std::size_t>(i)];
                        }
                    },
                    h
                );
                rel = std::min(rel, std::fabs(expect - num) / std::max({1e-6, l1, std::fabs(num)}));
            }
            if (rel > out.max_rel_error) {
                out.max_rel_error = rel;
                out.worst = what + (pass == 0 ? " (along sign(grad))" : " (random direction)");
            }
        }
        // 2. sampled single entries (diagnostic: float32 noise dominates entries far below the
        //    tensor's gradient scale, so these are compared against 1% of that scale).
        double scale = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            scale = std::max(scale, std::fabs(static_cast<double>(analytic[i])));
        }
        const double       floor = std::max(1e-6, 1e-2 * scale);
        const std::int64_t step  = std::max<std::int64_t>(1, n / samples);
        for (std::int64_t i = 0; i < n; i += step) {
            const float  k0  = keep[static_cast<std::size_t>(i)];
            const double num = numeric([&](float s) { v[i] = k0 + s; }, eps);
            const double a   = analytic[i];
            const double rel = std::fabs(a - num) / std::max(floor, std::fabs(a) + std::fabs(num));
            if (rel > out.entry_rel_error) {
                out.entry_rel_error = rel;
                out.entry_worst     = what + "[" + std::to_string(i) + "]";
            }
        }
    };
    if (float_input) {
        check(x.f32(), dx.f32(), x.numel(), "dx");
    }
    for (Parameter* p : layer.parameters()) {
        const Tensor g = p->grad.clone();
        check(p->value.f32(), g.f32(), p->value.numel(), p->name);
    }
    return out;
}

}  // namespace ml
