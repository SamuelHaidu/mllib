#pragma once
// Profiler: where the time goes, and why.
//
// Two kinds of records, both RAII and both free when profiling is off (one branch):
//   ML_PROF_SCOPE(name, tag)          a region (a module's forward / backward, a training
//                                     phase). Scopes nest into a tree.
//   ML_PROF_KERNEL(name, flops, bytes) one kernel call with its work: FLOPs and the minimum
//                                     bytes it must move (each input read once, each output
//                                     written once). Every ml::ops call records one, tagged
//                                     with the device it ran on.
//
// CPU kernels are timed on the host. iGPU kernels are timed with OpenCL event timestamps
// (execution on the GPU only); the rest of their host time (launch, waiting) is reported as
// overhead. While profiling, every GPU kernel is waited for, so the scope tree shows real time.
//
// report() prints
//   1. the measured peaks of each device used (CPU: single-thread FMA, DRAM and L2 triad;
//      iGPU: FMA, DRAM and L3 copy),
//   2. a roofline table per device: time, GFLOP/s, GB/s, arithmetic intensity (FLOP/byte),
//      memory- or compute-bound, the fraction of the attainable roofline reached, and the time
//      that reaching it would save,
//   3. the scope tree: inclusive / self time per module and phase, with its top kernels.
//
// Transcendentals (exp, log, sin, cos, sqrt, division) are counted as kTranscendentalFlops
// FLOPs each, roughly their cost in FMA slots.

#include <cstdio>

#include "ml/base.hpp"

namespace ml::prof {

inline constexpr double kTranscendentalFlops = 10.0;

class Kernel;

namespace detail {
extern bool    g_enabled;
extern double  g_device_seconds;  // GPU execution time so far (added by the iGPU runtime)
extern Kernel* g_current;         // innermost open kernel record
int            open_scope(const char* name, const char* tag);
void           close_scope(int node, double seconds);
int            current_node();
void           close_kernel(
              int node, const char* name, bool gpu, double wall, double device, double flops, double bytes
          );
}  // namespace detail

inline bool enabled() {
    return detail::g_enabled;
}
void enable(bool on = true);
void reset();  // drop every record (keeps the enabled flag)

struct Machine {
    double gflops    = 0;  // fp32 FMA peak
    double dram_gbs  = 0;  // large-buffer bandwidth
    double cache_gbs = 0;  // cache-resident bandwidth (CPU L2, iGPU L3)
};
const Machine& machine();      // CPU, single thread, measured once (about 0.3 s)
const Machine* gpu_machine();  // iGPU, measured once; nullptr without an iGPU

void report(std::FILE* out = stdout);

// Marks the innermost open kernel record as run on the iGPU (called by the ops dispatch).
void on_gpu();

class Scope {
public:
    Scope(const char* name, const char* tag = nullptr) {
        if (detail::g_enabled) {
            node_ = detail::open_scope(name, tag);
            t0_   = monotonic_seconds();
        }
    }
    ~Scope() {
        if (node_ >= 0) {
            detail::close_scope(node_, monotonic_seconds() - t0_);
        }
    }
    Scope(const Scope&)            = delete;
    Scope& operator=(const Scope&) = delete;

private:
    int    node_ = -1;
    double t0_   = 0;
};

class Kernel {
public:
    Kernel(const char* name, double flops, double bytes)
        : name_(name),
          flops_(flops),
          bytes_(bytes) {
        if (detail::g_enabled) {
            node_             = detail::current_node();
            t0_               = monotonic_seconds();
            dev0_             = detail::g_device_seconds;
            prev_             = detail::g_current;
            detail::g_current = this;
        }
    }
    ~Kernel() {
        if (node_ < 0) {
            return;
        }
        // Nested records (an op calling another op) are not counted twice.
        const double wall   = monotonic_seconds() - t0_ - child_wall_;
        const double device = detail::g_device_seconds - dev0_ - child_device_;
        detail::close_kernel(node_, name_, gpu_, wall, device, flops_, bytes_);
        detail::g_current = prev_;
        if (prev_ != nullptr) {
            prev_->child_wall_ += wall + child_wall_;
            prev_->child_device_ += device + child_device_;
        }
    }
    void mark_gpu() { gpu_ = true; }

    Kernel(const Kernel&)            = delete;
    Kernel& operator=(const Kernel&) = delete;

private:
    const char* name_;
    int         node_ = -1;
    bool        gpu_  = false;
    double      t0_ = 0, dev0_ = 0, child_wall_ = 0, child_device_ = 0;
    double      flops_, bytes_;
    Kernel*     prev_ = nullptr;
};

inline void on_gpu() {
    if (detail::g_current != nullptr) {
        detail::g_current->mark_gpu();
    }
}

}  // namespace ml::prof

#define ML_PROF_CAT2(a, b) a##b
#define ML_PROF_CAT(a, b)  ML_PROF_CAT2(a, b)
#define ML_PROF_SCOPE(...) ::ml::prof::Scope ML_PROF_CAT(ml_prof_scope_, __LINE__)(__VA_ARGS__)
#define ML_PROF_KERNEL(name, flops, bytes) \
    ::ml::prof::Kernel ML_PROF_CAT(ml_prof_kernel_, __LINE__)(name, flops, bytes)
