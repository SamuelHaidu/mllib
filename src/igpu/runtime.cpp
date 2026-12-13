#include "igpu/runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "igpu/elf64.hpp"
#include "igpu/embedded.hpp"
#include "ml/profile.hpp"

// Private to Intel's runtime headers.
#define CL_KERNEL_BINARY_PROGRAM_INTEL 0x407D

namespace ml::igpu {

namespace {

constexpr std::array<const char*, static_cast<std::size_t>(Isa::Count)> kIsaNames = {
    "ml_gemm", "ml_gemm_add", "ml_gemmt", "ml_gemmt_merge"
};

// OpenCL C sources, concatenated into one program.
constexpr std::array<const char*, 2> kSources = {"gemm.cl", "ml.cl"};

constexpr std::size_t kSlack = 256;  // the assembly reads a little past the end of a tensor

void check(cl_int err, const char* what) {
    if (err != CL_SUCCESS) {
        throw std::runtime_error(
            std::string("igpu: OpenCL ") + what + " failed (" + std::to_string(err) + ")"
        );
    }
}

std::string kernel_file(const std::string& name) {
    const std::string_view data = embedded(name);
    if (data.empty()) {
        throw std::runtime_error("igpu: " + name + " is not embedded in the library");
    }
    return std::string(data);
}

cl_device_id first_gpu() {
    cl_platform_id platforms[16];
    cl_uint        n = 0;
    if (clGetPlatformIDs(16, platforms, &n) != CL_SUCCESS) {
        return nullptr;
    }
    for (cl_uint i = 0; i < n; ++i) {
        cl_device_id d     = nullptr;
        cl_uint      found = 0;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1, &d, &found) == CL_SUCCESS
            && found > 0) {
            return d;
        }
    }
    return nullptr;
}

cl_program build(cl_context ctx, cl_device_id dev, const std::string& src, const char* opts) {
    cl_int      err = 0;
    const char* s   = src.c_str();
    cl_program  p   = clCreateProgramWithSource(ctx, 1, &s, nullptr, &err);
    check(err, "clCreateProgramWithSource");
    err = clBuildProgram(p, 1, &dev, opts, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::size_t size = 0;
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
        std::string log(size, '\0');
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
        throw std::runtime_error("igpu: kernel build failed:\n" + log);
    }
    return p;
}

// A copy of a zebin ELF whose section ".text.<kernel>" points at `isa`, appended at the end.
std::vector<unsigned char> zebin_replace(
    const std::vector<unsigned char>& zebin, const std::string& kernel, const std::string& isa
) {
    const std::size_t          aligned = (zebin.size() + 63) & ~std::size_t{63};
    std::vector<unsigned char> out(aligned + isa.size(), 0);
    if (zebin.size() < sizeof(elf64::FileHeader)
        || std::memcmp(zebin.data(), elf64::kMagic, sizeof elf64::kMagic) != 0) {
        throw std::runtime_error("igpu: driver binary is not a zebin ELF");
    }
    std::memcpy(out.data(), zebin.data(), zebin.size());
    std::memcpy(out.data() + aligned, isa.data(), isa.size());
    elf64::FileHeader eh;
    std::memcpy(&eh, out.data(), sizeof eh);
    const std::string    wanted = ".text." + kernel;
    elf64::SectionHeader names_sec;
    std::memcpy(
        &names_sec,
        out.data() + eh.e_shoff + (eh.e_shstrndx * sizeof(elf64::SectionHeader)),
        sizeof names_sec
    );
    for (int i = 0; i < eh.e_shnum; ++i) {
        unsigned char* at =
            out.data() + eh.e_shoff + (static_cast<std::size_t>(i) * sizeof(elf64::SectionHeader));
        elf64::SectionHeader sh;
        std::memcpy(&sh, at, sizeof sh);
        const char* nm =
            reinterpret_cast<const char*>(out.data() + names_sec.sh_offset + sh.sh_name);
        if (wanted == nm) {
            sh.sh_offset = aligned;
            sh.sh_size   = isa.size();
            std::memcpy(at, &sh, sizeof sh);
            return out;
        }
    }
    throw std::runtime_error("igpu: section " + wanted + " not in the driver binary");
}

}  // namespace

bool Runtime::available() {
    return first_gpu() != nullptr;
}

Runtime& Runtime::get() {
    static Runtime rt;
    return rt;
}

Runtime::Runtime() {
    const char*       mb  = std::getenv("ML_IGPU_ARENA_MB");
    const std::size_t mib = mb != nullptr ? std::strtoull(mb, nullptr, 10) : 1024;
    size_                 = mib << 20;
    if (size_ == 0 || size_ >= (std::size_t{1} << 32)) {
        throw std::runtime_error("igpu: ML_IGPU_ARENA_MB must be in 1 .. 4095");
    }
    device_ = first_gpu();
    if (device_ == nullptr) {
        throw std::runtime_error("igpu: no OpenCL GPU (is the user in the render group?)");
    }
    char name[256] = {};
    clGetDeviceInfo(device_, CL_DEVICE_NAME, sizeof name, name, nullptr);
    name_      = name;
    cl_int err = 0;
    context_   = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
    check(err, "clCreateContext");
    const cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    queue_ = clCreateCommandQueueWithProperties(context_, device_, props, &err);
    check(err, "clCreateCommandQueue");

    const auto map_new = [&](std::size_t bytes, void** map) {
        cl_mem m = clCreateBuffer(
            context_, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &err
        );
        check(err, "clCreateBuffer");
        *map = clEnqueueMapBuffer(
            queue_, m, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, bytes, 0, nullptr, nullptr, &err
        );
        check(err, "clEnqueueMapBuffer");
        return m;
    };
    void* map  = nullptr;
    arena_mem_ = map_new(size_, &map);
    arena_     = static_cast<std::uint8_t*>(map);
    jobs_mem_  = map_new(std::size_t{max_jobs_} * sizeof(Job), &map);
    jobs_      = static_cast<Job*>(map);
    free_.push_back({64, size_ - 64});  // offset 0 stays unused: a null offset is an error

    scratch_bytes_ = std::size_t{8} << 20;  // split-gemmt partial tiles, permanent
    scratch_       = allocate(scratch_bytes_);

    std::string src;
    for (const char* f : kSources) {
        src += kernel_file(f);
        src += "\n";
    }
    cl_prog_ = build(context_, device_, src, "-cl-std=CL3.0 -cl-mad-enable");

    // Assembly kernels: compile the stubs, swap our ISA in, reload, verify.
    cl_program  stub     = build(context_, device_, kernel_file("jobs.cl"), "-cl-std=CL3.0");
    std::size_t bin_size = 0;
    check(
        clGetProgramInfo(stub, CL_PROGRAM_BINARY_SIZES, sizeof bin_size, &bin_size, nullptr),
        "binary size"
    );
    std::vector<unsigned char> bin(bin_size);
    unsigned char*             bin_ptr = bin.data();
    check(
        clGetProgramInfo(stub, CL_PROGRAM_BINARIES, sizeof bin_ptr, &bin_ptr, nullptr), "binaries"
    );
    clReleaseProgram(stub);
    std::array<std::string, static_cast<std::size_t>(Isa::Count)> isa;
    for (std::size_t i = 0; i < kIsaNames.size(); ++i) {
        isa[i] = kernel_file(std::string(kIsaNames[i]) + ".bin");
        bin    = zebin_replace(bin, kIsaNames[i], isa[i]);
    }
    const unsigned char* bins[]  = {bin.data()};
    const std::size_t    sizes[] = {bin.size()};
    cl_int               status  = 0;
    isa_prog_ = clCreateProgramWithBinary(context_, 1, &device_, sizes, bins, &status, &err);
    check(err, "clCreateProgramWithBinary");
    check(status, "binary status");
    check(clBuildProgram(isa_prog_, 1, &device_, nullptr, nullptr, nullptr), "build ISA program");
    for (std::size_t i = 0; i < kIsaNames.size(); ++i) {
        isa_[i] = clCreateKernel(isa_prog_, kIsaNames[i], &err);
        check(err, "clCreateKernel(isa)");
        std::size_t loaded = 0;
        check(
            clGetKernelInfo(isa_[i], CL_KERNEL_BINARY_PROGRAM_INTEL, 0, nullptr, &loaded),
            "kernel binary"
        );
        std::string code(loaded, '\0');
        check(
            clGetKernelInfo(isa_[i], CL_KERNEL_BINARY_PROGRAM_INTEL, loaded, code.data(), nullptr),
            "kernel binary"
        );
        if (loaded < isa[i].size() || std::memcmp(code.data(), isa[i].data(), isa[i].size()) != 0) {
            throw std::runtime_error(
                std::string("igpu: driver is not running our ISA for ") + kIsaNames[i]
            );
        }
        check(clSetKernelArg(isa_[i], 0, sizeof(cl_mem), &jobs_mem_), "arg");
        check(clSetKernelArg(isa_[i], 1, sizeof(cl_mem), &arena_mem_), "arg");
        const std::uint32_t zero = 0;
        check(clSetKernelArg(isa_[i], 3, sizeof zero, &zero), "arg");
        check(clSetKernelArg(isa_[i], 4, sizeof(cl_mem), &arena_mem_), "arg");
    }
}

Runtime::~Runtime() {
    if (queue_ != nullptr) {
        clFinish(queue_);
    }
    for (auto& [n, k] : kernels_) {
        clReleaseKernel(k);
    }
    for (cl_kernel k : isa_) {
        if (k != nullptr) {
            clReleaseKernel(k);
        }
    }
    if (cl_prog_ != nullptr) {
        clReleaseProgram(cl_prog_);
    }
    if (isa_prog_ != nullptr) {
        clReleaseProgram(isa_prog_);
    }
    if (arena_mem_ != nullptr) {
        clEnqueueUnmapMemObject(queue_, arena_mem_, arena_, 0, nullptr, nullptr);
        clEnqueueUnmapMemObject(queue_, jobs_mem_, jobs_, 0, nullptr, nullptr);
        clFinish(queue_);
        clReleaseMemObject(arena_mem_);
        clReleaseMemObject(jobs_mem_);
    }
    if (queue_ != nullptr) {
        clReleaseCommandQueue(queue_);
    }
    if (context_ != nullptr) {
        clReleaseContext(context_);
    }
}

// ---- arena allocation ------------------------------------------------------------------------

Off Runtime::allocate(std::size_t bytes) {
    const std::size_t need = (std::max<std::size_t>(bytes, 4) + kSlack + 63) & ~std::size_t{63};
    for (std::size_t i = 0; i < free_.size(); ++i) {
        Block& b = free_[i];
        if (b.size < need) {
            continue;
        }
        const std::size_t off = b.off;
        b.off += need;
        b.size -= need;
        if (b.size == 0) {
            free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(i));
        }
        used_.push_back({off, need});
        return static_cast<Off>(off);
    }
    throw std::runtime_error(
        "igpu: arena full (" + std::to_string(bytes >> 20) + " MB requested, arena "
        + std::to_string(size_ >> 20) + " MB; raise ML_IGPU_ARENA_MB)"
    );
}

void Runtime::release(Off off) {
    // Freed memory may still be read by queued kernels: that is fine, everything that reuses
    // it is queued after them (in-order queue), and host writes go through sync().
    const auto it =
        std::find_if(used_.begin(), used_.end(), [&](const Block& b) { return b.off == off; });
    if (it == used_.end()) {
        return;
    }
    Block blk = *it;
    used_.erase(it);
    auto pos = std::lower_bound(
        free_.begin(), free_.end(), blk.off, [](const Block& b, std::size_t o) { return b.off < o; }
    );
    pos = free_.insert(pos, blk);
    if (pos + 1 != free_.end() && pos->off + pos->size == (pos + 1)->off) {  // merge right
        pos->size += (pos + 1)->size;
        free_.erase(pos + 1);
    }
    if (pos != free_.begin() && (pos - 1)->off + (pos - 1)->size == pos->off) {  // merge left
        (pos - 1)->size += pos->size;
        free_.erase(pos);
    }
}

std::size_t Runtime::memory_used() const {
    std::size_t total = std::size_t{max_jobs_} * sizeof(Job);
    for (const Block& b : used_) {
        total += b.size;
    }
    return total;
}

// ---- kernels ---------------------------------------------------------------------------------

cl_kernel Runtime::kernel(const char* name) {
    for (auto& [n, k] : kernels_) {
        if (n == name) {
            return k;
        }
    }
    cl_int    err = 0;
    cl_kernel k   = clCreateKernel(cl_prog_, name, &err);
    check(err, name);
    check(clSetKernelArg(k, 0, sizeof(cl_mem), &arena_mem_), "arena arg");
    kernels_.emplace_back(name, k);
    return k;
}

void Runtime::set_arg(cl_kernel k, cl_uint i, std::uint32_t v) {
    check(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg");
}
void Runtime::set_arg(cl_kernel k, cl_uint i, int v) {
    check(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg");
}
void Runtime::set_arg(cl_kernel k, cl_uint i, float v) {
    check(clSetKernelArg(k, i, sizeof v, &v), "clSetKernelArg");
}

void Runtime::set_arg(cl_kernel k, cl_uint i, LocalBytes v) {
    check(clSetKernelArg(k, i, v.bytes, nullptr), "clSetKernelArg");
}

void Runtime::enqueue(cl_kernel k, std::size_t global, std::size_t local) {
    if (global == 0) {
        return;
    }
    const std::size_t g      = ((global + local - 1) / local) * local;
    const bool        timing = prof::enabled();
    cl_event          ev     = nullptr;
    check(
        clEnqueueNDRangeKernel(
            queue_, k, 1, nullptr, &g, &local, 0, nullptr, timing ? &ev : nullptr
        ),
        "clEnqueueNDRangeKernel"
    );
    dirty_ = true;
    if (timing) {
        prof::detail::g_device_seconds += event_seconds(ev);
    }
}

double Runtime::event_seconds(cl_event ev) {
    check(clWaitForEvents(1, &ev), "clWaitForEvents");
    cl_ulong s = 0, e = 0;
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof s, &s, nullptr);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof e, &e, nullptr);
    clReleaseEvent(ev);
    return static_cast<double>(e - s) * 1e-9;
}

void Runtime::measure_peaks(double& gflops, double& dram_gbs, double& cache_gbs) {
    sync();
    const auto timed = [&](const char* name, std::size_t global, std::size_t local, auto... args) {
        cl_kernel k = kernel(name);
        set_args(k, 1, args...);
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            cl_event ev = nullptr;
            check(
                clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, &local, 0, nullptr, &ev),
                "clEnqueueNDRangeKernel"
            );
            best = std::min(best, event_seconds(ev));
        }
        return best;
    };
    // FMA: 2^18 work-items x 512 iterations x 4 float4 chains x 2 FLOP x 4 lanes
    constexpr std::size_t kItems = std::size_t{1} << 18;
    constexpr int         kIters = 512;
    const Off             out    = allocate(kItems * 4);
    gflops = 32.0 * kIters * kItems / timed("peak_fma", kItems, 64, out / 4, kIters) / 1e9;
    release(out);
    // Bandwidth: copy (read + write) of a 64 MB buffer, and of a 1 MB one (L3 resident).
    for (const std::size_t words : {std::size_t{16} << 20, std::size_t{256} << 10}) {
        const Off    a = allocate(words * 4), b = allocate(words * 4);
        const double t = timed("copy_f", words, 64, a / 4, b / 4, static_cast<int>(words));
        (words > (std::size_t{1} << 20) ? dram_gbs : cache_gbs) =
            8.0 * static_cast<double>(words) / t / 1e9;
        release(a);
        release(b);
    }
}

void Runtime::enqueue2(
    cl_kernel k, std::size_t gx, std::size_t gy, std::size_t lx, std::size_t ly
) {
    if (gx == 0 || gy == 0) {
        return;
    }
    const std::size_t g[2]   = {((gx + lx - 1) / lx) * lx, ((gy + ly - 1) / ly) * ly};
    const std::size_t l[2]   = {lx, ly};
    const bool        timing = prof::enabled();
    cl_event          ev     = nullptr;
    check(
        clEnqueueNDRangeKernel(queue_, k, 2, nullptr, g, l, 0, nullptr, timing ? &ev : nullptr),
        "clEnqueueNDRangeKernel2"
    );
    dirty_ = true;
    if (timing) {
        prof::detail::g_device_seconds += event_seconds(ev);
    }
}

Job& Runtime::job() {
    if (jobs_top_ >= max_jobs_) {
        throw std::runtime_error("igpu: job table full");
    }
    Job& j = jobs_[jobs_top_++];
    j      = Job{};
    return j;
}

void Runtime::reserve_jobs(std::uint32_t n) {
    if (jobs_top_ + n > max_jobs_) {
        sync();  // everything queued has run: the table can be reused
        jobs_top_ = 0;
    }
}

void Runtime::dispatch(Isa k, std::uint32_t first, std::uint32_t count) {
    if (count == 0) {
        return;
    }
    cl_kernel kk = isa_[static_cast<std::size_t>(k)];
    check(clSetKernelArg(kk, 2, sizeof first, &first), "first");
    enqueue(kk, std::size_t{count} * 8, 8);
}

void Runtime::sync() {
    if (!dirty_) {
        return;
    }
    check(clFinish(queue_), "clFinish");
    dirty_    = false;
    jobs_top_ = 0;
}

// ---- GEMM ------------------------------------------------------------------------------------

void Runtime::gemm_generic(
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
) {
    cl_kernel kk = kernel("gemm_generic");
    set_args(kk, 1, a / 4, a_rs, a_cs, b / 4, b_rs, b_cs, c / 4, c_rs, m, n, k, beta);
    enqueue2(kk, static_cast<std::size_t>(n), static_cast<std::size_t>(m), 16, 16);
}

namespace {
bool aligned16(Off o, int ld) {
    return o % 16 == 0 && ld % 4 == 0;
}
}  // namespace

void Runtime::gemm(Off a, int lda, Off b, int ldb, Off c, int ldc, int m, int n, int k, bool acc) {
    if (m == 0 || n == 0) {
        return;
    }
    if (m % 16 != 0 || n % 32 != 0 || k % 16 != 0 || k == 0 || !aligned16(a, lda)
        || !aligned16(b, ldb) || !aligned16(c, ldc)) {
        gemm_generic(a, lda, 1, b, ldb, 1, c, ldc, m, n, k, acc ? 1.0F : 0.0F);
        return;
    }
    reserve_jobs(static_cast<std::uint32_t>((m / 16) * (n / 32)));
    const std::uint32_t first = jobs_top_;
    for (int r = 0; r < m; r += 16) {
        for (int col = 0; col < n; col += 32) {
            Job& j = job();
            j.f[0] = a + static_cast<Off>(r * lda * 4);
            j.f[1] = static_cast<Off>(lda * 4);
            j.f[2] = b + static_cast<Off>(col * 4);
            j.f[3] = static_cast<Off>(ldb * 4);
            j.f[4] = c + static_cast<Off>((r * ldc + col) * 4);
            j.f[5] = static_cast<Off>(ldc * 4);
            j.f[6] = static_cast<Off>(k / 16);
            j.f[7] = j.f[4];  // gemm_add: R = C
            j.f[8] = j.f[5];
        }
    }
    dispatch(acc ? Isa::GemmAdd : Isa::Gemm, first, jobs_top_ - first);
}

void Runtime::gemm_nt(Off a, Off b, Off c, int m, int n, int k, bool acc) {
    if (m == 0 || n == 0) {
        return;
    }
    if (m % 16 != 0 || n % 32 != 0 || k % 16 != 0 || k == 0 || !aligned16(a, k)
        || !aligned16(c, n)) {
        gemm_generic(a, k, 1, b, 1, k, c, n, m, n, k, acc ? 1.0F : 0.0F);
        return;
    }
    const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(n) * 4;
    if (bytes > tr_tmp_bytes_) {
        if (tr_tmp_bytes_ != 0) {
            release(tr_tmp_);
        }
        tr_tmp_       = allocate(bytes);
        tr_tmp_bytes_ = bytes;
    }
    transpose(b, tr_tmp_, n, k);
    gemm(a, k, tr_tmp_, n, c, n, m, n, k, acc);
}

void Runtime::transpose(Off src, Off dst, int rows, int cols) {
    const auto round16 = [](int n) {
        return static_cast<std::size_t>((n + 15) / 16 * 16);
    };
    run2("transpose", round16(cols), round16(rows), 16, 16, src / 4, dst / 4, rows, cols);
}

namespace {
void fill_job(Job& j, const Runtime::Tile& t, int steps) {
    j.f[0] = t.a;
    j.f[1] = static_cast<Off>(t.lda * 4);
    j.f[2] = t.b;
    j.f[3] = static_cast<Off>(t.ldb * 4);
    j.f[4] = t.c;
    j.f[5] = static_cast<Off>(t.ldc * 4);
    j.f[6] = static_cast<Off>(steps);
}

void check_pairs(const std::vector<Runtime::Tile>& tiles) {
    for (std::size_t i = 0; i + 1 < tiles.size(); i += 2) {
        if (tiles[i].inner != tiles[i + 1].inner) {
            throw std::runtime_error("igpu: paired GEMM tiles need the same inner length");
        }
    }
}
}  // namespace

void Runtime::gemm_tiles(const std::vector<Tile>& tiles) {
    check_pairs(tiles);
    reserve_jobs(static_cast<std::uint32_t>(tiles.size()));
    const std::uint32_t first = jobs_top_;
    for (const Tile& t : tiles) {
        fill_job(job(), t, t.inner / 16);
    }
    dispatch(Isa::Gemm, first, jobs_top_ - first);
}

void Runtime::gemmt_tiles(const std::vector<Tile>& tiles) {
    check_pairs(tiles);
    reserve_jobs(static_cast<std::uint32_t>(tiles.size()));
    const std::uint32_t first = jobs_top_;
    for (const Tile& t : tiles) {
        fill_job(job(), t, t.inner / 4);
    }
    dispatch(Isa::Gemmt, first, jobs_top_ - first);
}

void Runtime::gemmt(Off a, int lda, Off b, int ldb, Off c, int ldc, int m, int k, int n, bool acc) {
    if (k == 0 || n == 0) {
        return;
    }
    if (n < 32 && m >= 256) {
        // Few output columns (e.g. temperature weights): one work-group per output reduces over
        // the shared rows, instead of one work-item looping over them.
        run("gemmt_small",
            static_cast<std::size_t>(k) * static_cast<std::size_t>(n) * 256,
            256,
            a / 4,
            lda,
            b / 4,
            ldb,
            c / 4,
            ldc,
            m,
            k,
            n,
            acc ? 1 : 0);
        return;
    }
    if (m == 0 || k % 16 != 0 || n % 32 != 0 || m % 4 != 0 || !aligned16(a, lda)
        || !aligned16(b, ldb) || !aligned16(c, ldc) || (acc && ldc != n)) {
        gemm_generic(a, 1, lda, b, ldb, 1, c, ldc, k, n, m, acc ? 1.0F : 0.0F);
        return;
    }
    if (acc) {
        // The assembly gemmt only overwrites: compute into a reused temporary, then add it
        // into C. The in-order queue makes reusing the temporary across calls safe.
        const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(n) * 4;
        if (bytes > acc_tmp_bytes_) {
            if (acc_tmp_bytes_ != 0) {
                release(acc_tmp_);
            }
            acc_tmp_       = allocate(bytes);
            acc_tmp_bytes_ = bytes;
        }
        gemmt(a, lda, b, ldb, acc_tmp_, n, m, k, n, false);
        const int count = k * n;
        run("axpy",
            static_cast<std::size_t>((count + 255) / 256 * 256),
            256,
            acc_tmp_ / 4,
            c / 4,
            count,
            1.0F);
        return;
    }
    // Split the shared rows so few output tiles still fill the GPU: each slice writes a
    // partial tile to scratch, then one merge sums them.
    const int tiles  = (k / 16) * (n / 32);
    int       slices = 1;
    while (tiles * slices < 512 && (m / (slices * 2)) % 4 == 0 && m / (slices * 2) >= 64
           && static_cast<std::size_t>(tiles) * static_cast<std::size_t>(slices) * 4096
                  <= scratch_bytes_) {
        slices *= 2;
    }
    reserve_jobs(static_cast<std::uint32_t>(tiles * (slices + 1)));
    if (slices == 1) {
        const std::uint32_t first = jobs_top_;
        for (int t = 0; t < tiles; ++t) {
            const int r   = (t / (n / 32)) * 16;
            const int col = (t % (n / 32)) * 32;
            Job&      j   = job();
            j.f[0]        = a + static_cast<Off>(r * 4);
            j.f[1]        = static_cast<Off>(lda * 4);
            j.f[2]        = b + static_cast<Off>(col * 4);
            j.f[3]        = static_cast<Off>(ldb * 4);
            j.f[4]        = c + static_cast<Off>((r * ldc + col) * 4);
            j.f[5]        = static_cast<Off>(ldc * 4);
            j.f[6]        = static_cast<Off>(m / 4);
        }
        dispatch(Isa::Gemmt, first, jobs_top_ - first);
        return;
    }
    const int           rows  = m / slices;
    const std::uint32_t first = jobs_top_;
    for (int t = 0; t < tiles; ++t) {
        const int r   = (t / (n / 32)) * 16;
        const int col = (t % (n / 32)) * 32;
        for (int s = 0; s < slices; ++s) {
            Job& j = job();
            j.f[0] = a + static_cast<Off>((s * rows * lda + r) * 4);
            j.f[1] = static_cast<Off>(lda * 4);
            j.f[2] = b + static_cast<Off>((s * rows * ldb + col) * 4);
            j.f[3] = static_cast<Off>(ldb * 4);
            j.f[4] = scratch_ + static_cast<Off>((t * slices + s) * 2048);
            j.f[5] = 128;
            j.f[6] = static_cast<Off>(rows / 4);
        }
    }
    dispatch(Isa::Gemmt, first, jobs_top_ - first);
    const std::uint32_t first2 = jobs_top_;
    for (int t = 0; t < tiles; ++t) {
        const int r   = (t / (n / 32)) * 16;
        const int col = (t % (n / 32)) * 32;
        Job&      j   = job();
        j.f[0]        = scratch_ + static_cast<Off>(t * slices * 2048);
        j.f[1]        = static_cast<Off>(slices);
        j.f[2]        = c + static_cast<Off>((r * ldc + col) * 4);
        j.f[3]        = static_cast<Off>(ldc * 4);
    }
    dispatch(Isa::GemmtMerge, first2, jobs_top_ - first2);
}

}  // namespace ml::igpu
