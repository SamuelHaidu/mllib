#pragma once
// iGPU runtime (Intel Iris Xe through OpenCL): one device, one
// in-order queue, one zero-copy arena (CPU and GPU share memory: tensors are offsets into it),
// a job table for the hand-written Xe-LP assembly GEMMs (tools/isagen.cpp) and OpenCL C
// kernels (kernels/*.cl) for everything else. Internal to mllib: ops.cpp talks to it.

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ml::igpu {

using Off = std::uint32_t;  // byte offset into the arena (the arena is below 4 GB)

struct LocalBytes {  // kernel argument: a "local float*" of this many bytes
    std::size_t bytes;
};

enum class Isa : std::uint8_t { Gemm, GemmAdd, Gemmt, GemmtMerge, Count };

struct Job {
    std::array<std::uint32_t, 16> f{};
};

class Runtime {
public:
    // The process-wide runtime, created on first use. Arena size: ML_IGPU_ARENA_MB (default
    // 1024). Throws if there is no GPU or the kernels are not built.
    static Runtime& get();
    static bool     available();

    Runtime(const Runtime&)            = delete;
    Runtime& operator=(const Runtime&) = delete;
    ~Runtime();

    const std::string& device_name() const { return name_; }
    std::uint8_t*      base() { return arena_; }

    // Arena allocation (first fit, coalescing free list). 64-byte aligned, 256 bytes of slack
    // after every block (the assembly reads a little past the end). Not zeroed.
    Off  allocate(std::size_t bytes);
    void release(Off off);

    // C[m,n] (+)= A[m,k] B[k,n], strides in floats. Assembly when the shape and alignment fit.
    void gemm(Off a, int lda, Off b, int ldb, Off c, int ldc, int m, int n, int k, bool acc);
    // C[k,n] (+)= A[m,k]^T B[m,n] (sum over the m shared rows).
    void gemmt(Off a, int lda, Off b, int ldb, Off c, int ldc, int m, int k, int n, bool acc);
    // Generic strided GEMM: C(i,j) = beta C(i,j) + sum_p A(i,p) B(p,j), element strides.
    void gemm_generic(
        Off   a,
        int   a_rs,
        int   a_cs,
        Off   b,
        int   b_rs,
        int   b_cs,
        Off   c,
        int   c_rs,
        int   m,
        int   n,
        int   k,
        float beta
    );

    // OpenCL C kernel by name. The arena is argument 0; then Off / int / uint / float.
    template <class... A>
    void run(const char* name, std::size_t global, std::size_t local, const A&... args) {
        cl_kernel k = kernel(name);
        set_args(k, 1, args...);
        enqueue(k, global, local);
    }

    // C[m, n] (+)= A[m, k] B^T with B stored [n, k]: transposes B into a reused temporary, then
    // the assembly gemm (falls back to the generic kernel when not aligned).
    void gemm_nt(Off a, Off b, Off c, int m, int n, int k, bool acc);

    // Same with a 2-D range.
    template <class... A>
    void run2(
        const char* name,
        std::size_t gx,
        std::size_t gy,
        std::size_t lx,
        std::size_t ly,
        const A&... args
    ) {
        cl_kernel k = kernel(name);
        set_args(k, 1, args...);
        enqueue2(k, gx, gy, lx, ly);
    }

    void sync();  // wait for everything queued (no-op when nothing is pending)

    // Peaks for the profiler, from OpenCL event times: fp32 FMA GFLOP/s, and the bandwidth of a
    // 64 MB copy (DRAM) and of a 1 MB copy (L3 resident).
    void measure_peaks(double& gflops, double& dram_gbs, double& cache_gbs);

private:
    Runtime();
    cl_kernel kernel(const char* name);
    void      enqueue(cl_kernel k, std::size_t global, std::size_t local);
    double    event_seconds(cl_event ev);  // waits; execution time of the command
    void      enqueue2(cl_kernel k, std::size_t gx, std::size_t gy, std::size_t lx, std::size_t ly);
    void      dispatch(Isa k, std::uint32_t first, std::uint32_t count);
    Job&      job();
    void      reserve_jobs(std::uint32_t n);
    void      set_arg(cl_kernel k, cl_uint i, std::uint32_t v);
    void      set_arg(cl_kernel k, cl_uint i, int v);
    void      set_arg(cl_kernel k, cl_uint i, float v);
    void      set_arg(cl_kernel k, cl_uint i, LocalBytes v);
    void      set_args(cl_kernel, cl_uint) {}
    template <class T, class... A>
    void set_args(cl_kernel k, cl_uint i, const T& v, const A&... rest) {
        set_arg(k, i, v);
        set_args(k, i + 1, rest...);
    }

    struct Block {
        std::size_t off, size;
    };

    cl_device_id                                                device_   = nullptr;
    cl_context                                                  context_  = nullptr;
    cl_command_queue                                            queue_    = nullptr;
    cl_program                                                  cl_prog_  = nullptr;
    cl_program                                                  isa_prog_ = nullptr;
    std::array<cl_kernel, static_cast<std::size_t>(Isa::Count)> isa_{};
    std::vector<std::pair<std::string, cl_kernel>>              kernels_;
    cl_mem                                                      arena_mem_ = nullptr;
    cl_mem                                                      jobs_mem_  = nullptr;
    std::uint8_t*                                               arena_     = nullptr;
    Job*                                                        jobs_      = nullptr;
    std::size_t                                                 size_      = 0;
    std::vector<Block>                                          free_;  // sorted by offset
    std::vector<Block>                                          used_;
    std::uint32_t                                               max_jobs_      = 1U << 18;
    std::uint32_t                                               jobs_top_      = 0;
    Off                                                         scratch_       = 0;
    std::size_t                                                 scratch_bytes_ = 0;
    Off                                                         acc_tmp_ = 0;  // gemmt += temp
    std::size_t                                                 acc_tmp_bytes_ = 0;
    Off                                                         tr_tmp_        = 0;  // gemm_nt B^T
    std::size_t                                                 tr_tmp_bytes_  = 0;
    bool                                                        dirty_         = false;
    std::string                                                 name_;
};

}  // namespace ml::igpu
