#include "ml/profile.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

#include "igpu/backend.hpp"
#include "ml/base.hpp"

namespace ml::prof {

namespace detail {
bool    g_enabled        = false;
double  g_device_seconds = 0;
Kernel* g_current        = nullptr;
}  // namespace detail

namespace {

struct KernelStats {
    std::string name;
    bool        gpu      = false;
    long long   calls    = 0;
    double      seconds  = 0;  // CPU: host time; GPU: execution time on the GPU
    double      overhead = 0;  // GPU: host time beyond execution (launch, waiting)
    double      flops = 0, bytes = 0;
};

struct Node {
    std::string              name;
    std::string              tag;
    int                      parent = -1;
    std::vector<int>         children;
    std::vector<KernelStats> kernels;
    long long                calls   = 0;
    double                   seconds = 0;
};

struct State {
    std::vector<Node> nodes;
    std::vector<int>  stack;
    double            t0 = 0;

    void clear() {
        nodes.assign(1, Node{});
        nodes[0].name = "total";
        stack.assign(1, 0);
        t0 = detail::now();
    }
};

State& state() {
    static State s = [] {
        State st;
        st.clear();
        return st;
    }();
    return s;
}

void add(KernelStats& e, const KernelStats& k) {
    e.calls += k.calls;
    e.seconds += k.seconds;
    e.overhead += k.overhead;
    e.flops += k.flops;
    e.bytes += k.bytes;
}

}  // namespace

namespace detail {

double now() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

int open_scope(const char* name, const char* tag) {
    State&      s      = state();
    const int   parent = s.stack.back();
    const char* t      = tag != nullptr ? tag : "";
    for (const int c : s.nodes[static_cast<std::size_t>(parent)].children) {
        const Node& n = s.nodes[static_cast<std::size_t>(c)];
        if (n.name == name && n.tag == t) {
            s.stack.push_back(c);
            return c;
        }
    }
    Node n;
    n.name   = name;
    n.tag    = t;
    n.parent = parent;
    s.nodes.push_back(std::move(n));
    const int id = static_cast<int>(s.nodes.size()) - 1;
    s.nodes[static_cast<std::size_t>(parent)].children.push_back(id);
    s.stack.push_back(id);
    return id;
}

void close_scope(int node, double seconds) {
    State& s = state();
    Node&  n = s.nodes[static_cast<std::size_t>(node)];
    ++n.calls;
    n.seconds += seconds;
    if (s.stack.size() > 1 && s.stack.back() == node) {
        s.stack.pop_back();
    }
}

int current_node() {
    return state().stack.back();
}

void close_kernel(
    int node, const char* name, bool gpu, double wall, double device, double flops, double bytes
) {
    KernelStats k;
    k.name     = name;
    k.gpu      = gpu;
    k.calls    = 1;
    k.seconds  = gpu ? device : wall;
    k.overhead = gpu ? std::max(0.0, wall - device) : 0.0;
    k.flops    = flops;
    k.bytes    = bytes;
    auto& ks   = state().nodes[static_cast<std::size_t>(node)].kernels;
    for (KernelStats& e : ks) {
        if (e.name == k.name && e.gpu == k.gpu) {
            add(e, k);
            return;
        }
    }
    ks.push_back(k);
}

}  // namespace detail

void enable(bool on) {
    if (on && !detail::g_enabled) {
        state().t0 = detail::now();
    }
    detail::g_enabled = on;
}

void reset() {
    state().clear();
}

// ---- machine peaks ---------------------------------------------------------------------------

namespace {

using v16 = float __attribute__((vector_size(64)));

double measure_fma() {
    volatile float va = 0.999F, vb = 1e-4F;
    const v16      a = v16{} + va;
    const v16      b = v16{} + vb;
    v16            acc[12];
    for (int i = 0; i < 12; ++i) {
        acc[i] = v16{} + static_cast<float>(i);
    }
    constexpr long kIters = 20'000'000;
    double         best   = 0;
    for (int rep = 0; rep < 3; ++rep) {
        const double t0 = detail::now();
        for (long it = 0; it < kIters; ++it) {
            for (v16& x : acc) {
                x = x * a + b;
            }
        }
        const double dt = detail::now() - t0;
        best            = std::max(best, 2.0 * 16 * 12 * static_cast<double>(kIters) / dt);
    }
    volatile float sink = 0;
    for (const v16& x : acc) {
        sink = sink + x[0];
    }
    return best / 1e9;
}

// a = b + s c over n floats, `reps` times; GB/s counting 3 streams.
double measure_triad(std::size_t n, int reps) {
    std::vector<float> a(n, 0.0F), b(n, 1.0F), c(n, 2.0F);
    volatile float     vs   = 0.5F;
    const float        s    = vs;
    double             best = 0;
    for (int rep = 0; rep < 3; ++rep) {
        const double t0 = detail::now();
        for (int r = 0; r < reps; ++r) {
            float*       pa = a.data();
            const float* pb = b.data();
            const float* pc = c.data();
            for (std::size_t i = 0; i < n; ++i) {
                pa[i] = pb[i] + s * pc[i];
            }
            b[static_cast<std::size_t>(r) % n] += 1e-7F;  // keep the loop from being collapsed
        }
        const double dt = detail::now() - t0;
        best            = std::max(best, 3.0 * 4.0 * static_cast<double>(n) * reps / dt);
    }
    volatile float sink = a[n / 2];
    (void)sink;
    return best / 1e9;
}

}  // namespace

const Machine& machine() {
    static const Machine m = [] {
        Machine r;
        r.gflops    = measure_fma();
        r.dram_gbs  = measure_triad(std::size_t{16} << 20, 2);     // 3 x 64 MB
        r.cache_gbs = measure_triad(std::size_t{16} << 10, 3000);  // 3 x 64 KB: L2
        return r;
    }();
    return m;
}

const Machine* gpu_machine() {
    static const Machine m = [] {
        Machine r;
        if (igpu::available()) {
            igpu::measure_peaks(r.gflops, r.dram_gbs, r.cache_gbs);
        }
        return r;
    }();
    return m.gflops > 0 ? &m : nullptr;
}

// ---- report ----------------------------------------------------------------------------------

namespace {

// A call moving less than this is judged against cache bandwidth (CPU L2, iGPU L3).
constexpr double kCpuCacheBytes = 1 << 20;
constexpr double kGpuCacheBytes = 8 << 20;

struct Roof {
    double min_seconds = 0;  // time at the roofline
    bool   compute     = false;
    bool   cache       = false;
};

Roof roof(const KernelStats& k, const Machine& m) {
    Roof         r;
    const double per_call = k.calls > 0 ? k.bytes / static_cast<double>(k.calls) : 0;
    r.cache               = per_call < (k.gpu ? kGpuCacheBytes : kCpuCacheBytes);
    const double bw       = (r.cache ? m.cache_gbs : m.dram_gbs) * 1e9;
    const double tc       = k.flops / (m.gflops * 1e9);
    const double tm       = k.bytes / bw;
    r.compute             = tc >= tm;
    r.min_seconds         = std::max(tc, tm);
    return r;
}

void print_tree(std::FILE* out, const State& s, int id, int depth, double total) {
    const Node& n       = s.nodes[static_cast<std::size_t>(id)];
    double      child_s = 0;
    for (const int c : n.children) {
        child_s += s.nodes[static_cast<std::size_t>(c)].seconds;
    }
    double kern_s = 0;
    for (const KernelStats& k : n.kernels) {
        kern_s += k.seconds + k.overhead;
    }
    const double incl = id == 0 ? total : n.seconds;
    std::string  label(static_cast<std::size_t>(2 * depth), ' ');
    label += n.name;
    if (!n.tag.empty()) {
        label += " [" + n.tag + "]";
    }
    if (label.size() > 40) {
        label = label.substr(0, 39) + "~";
    }
    std::vector<KernelStats> ks = n.kernels;
    std::sort(ks.begin(), ks.end(), [](const auto& a, const auto& b) {
        return a.seconds + a.overhead > b.seconds + b.overhead;
    });
    std::string top;
    for (std::size_t i = 0; i < std::min<std::size_t>(3, ks.size()); ++i) {
        char buf[96];
        std::snprintf(
            buf,
            sizeof buf,
            "%s%s%s %.0f%%",
            top.empty() ? "" : ", ",
            ks[i].name.c_str(),
            ks[i].gpu ? "@gpu" : "",
            incl > 0 ? 100.0 * (ks[i].seconds + ks[i].overhead) / incl : 0.0
        );
        top += buf;
    }
    std::fprintf(
        out,
        " %-40s %8lld %10.2f %6.1f %10.2f  %s\n",
        label.c_str(),
        id == 0 ? 1LL : n.calls,
        1e3 * incl,
        total > 0 ? 100.0 * incl / total : 0.0,
        1e3 * std::max(0.0, incl - child_s - kern_s),
        top.c_str()
    );
    std::vector<int> kids = n.children;
    std::sort(kids.begin(), kids.end(), [&](int a, int b) {
        return s.nodes[static_cast<std::size_t>(a)].seconds
               > s.nodes[static_cast<std::size_t>(b)].seconds;
    });
    for (const int c : kids) {
        print_tree(out, s, c, depth + 1, total);
    }
}

void print_kernels(
    std::FILE* out, std::vector<KernelStats> all, const Machine& m, bool gpu, double total
) {
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
        return a.seconds + a.overhead > b.seconds + b.overhead;
    });
    std::fprintf(
        out,
        " %-20s %8s %10s %6s %8s %8s %8s %7s  %-13s %8s %8s%s\n",
        gpu ? "iGPU kernel" : "CPU kernel",
        "calls",
        gpu ? "gpu ms" : "time ms",
        "%",
        "us/call",
        "GFLOP/s",
        "GB/s",
        "FLOP/B",
        "bound",
        "roofline",
        "save ms",
        gpu ? "  launch ms" : ""
    );
    double busy = 0, over = 0, save_all = 0;
    for (const KernelStats& k : all) {
        const Roof   r    = roof(k, m);
        const double save = std::max(0.0, k.seconds - r.min_seconds);
        busy += k.seconds;
        over += k.overhead;
        save_all += save;
        char launch[32] = "";
        if (gpu) {
            std::snprintf(launch, sizeof launch, " %10.2f", 1e3 * k.overhead);
        }
        const char* bound = r.compute ? "compute"
                            : r.cache ? (gpu ? "memory (L3)" : "memory (L2)")
                                      : "memory (DRAM)";
        std::fprintf(
            out,
            " %-20s %8lld %10.2f %6.1f %8.2f %8.1f %8.1f %7.2f  %-13s %7.1f%% %8.2f%s\n",
            k.name.c_str(),
            k.calls,
            1e3 * k.seconds,
            total > 0 ? 100.0 * k.seconds / total : 0.0,
            k.calls > 0 ? 1e6 * k.seconds / static_cast<double>(k.calls) : 0.0,
            k.seconds > 0 ? k.flops / k.seconds / 1e9 : 0.0,
            k.seconds > 0 ? k.bytes / k.seconds / 1e9 : 0.0,
            k.bytes > 0 ? k.flops / k.bytes : 0.0,
            bound,
            k.seconds > 0 ? 100.0 * r.min_seconds / k.seconds : 0.0,
            1e3 * save,
            launch
        );
    }
    if (gpu) {
        std::fprintf(
            out,
            " iGPU: %.2f ms executing, %.2f ms launch / wait overhead on the host; at the "
            "roofline the kernels would save %.2f ms\n",
            1e3 * busy,
            1e3 * over,
            1e3 * save_all
        );
    } else {
        std::fprintf(
            out,
            " CPU: %.2f ms in kernels; at the roofline they would save %.2f ms\n",
            1e3 * busy,
            1e3 * save_all
        );
    }
}

}  // namespace

void report(std::FILE* out) {
    const State&      s     = state();
    const double      total = detail::now() - s.t0;
    const std::string rule(124, '-');

    std::vector<KernelStats> cpu, gpu;
    for (const Node& n : s.nodes) {
        for (const KernelStats& k : n.kernels) {
            auto& into = k.gpu ? gpu : cpu;
            auto  it   = std::find_if(into.begin(), into.end(), [&](const KernelStats& e) {
                return e.name == k.name;
            });
            if (it == into.end()) {
                into.push_back(k);
            } else {
                add(*it, k);
            }
        }
    }

    std::fprintf(out, "\n%s\n profile: %.3f s wall\n", rule.c_str(), total);
    const Machine& m = machine();
    std::fprintf(
        out,
        " CPU, 1 thread: %.1f GFLOP/s fp32 FMA | DRAM %.1f GB/s | L2 %.1f GB/s | ridge %.1f "
        "FLOP/B (DRAM)\n",
        m.gflops,
        m.dram_gbs,
        m.cache_gbs,
        m.gflops / m.dram_gbs
    );
    const Machine* g = gpu.empty() ? nullptr : gpu_machine();
    if (g != nullptr) {
        std::fprintf(
            out,
            " iGPU: %.1f GFLOP/s fp32 FMA | DRAM %.1f GB/s | L3 %.1f GB/s | ridge %.1f FLOP/B "
            "(DRAM). gpu ms = execution on the GPU (OpenCL events); launch ms = host time "
            "beyond it\n",
            g->gflops,
            g->dram_gbs,
            g->cache_gbs,
            g->gflops / g->dram_gbs
        );
    }
    std::fprintf(
        out,
        " roofline %% = time at the roofline / measured time (100%% = at the hardware limit)\n%s\n",
        rule.c_str()
    );
    if (g != nullptr) {
        print_kernels(out, gpu, *g, true, total);
        std::fprintf(out, "%s\n", rule.c_str());
    }
    if (!cpu.empty()) {
        print_kernels(out, cpu, m, false, total);
        std::fprintf(out, "%s\n", rule.c_str());
    }
    std::fprintf(
        out,
        " %-40s %8s %10s %6s %10s  %s\n",
        "scope",
        "calls",
        "total ms",
        "%",
        "self ms",
        "top kernels (share of the scope)"
    );
    print_tree(out, s, 0, 0, total);
    std::fprintf(out, "%s\n", rule.c_str());
}

}  // namespace ml::prof
