#include "igpu/backend.hpp"

#include "ml/base.hpp"

#ifdef ML_HAVE_IGPU
#include "igpu/runtime.hpp"
#endif

namespace ml::igpu {

#ifdef ML_HAVE_IGPU

bool built() {
    return true;
}
bool available() {
    return Runtime::available();
}
std::uint32_t allocate(std::size_t bytes) {
    return Runtime::get().allocate(bytes);
}
void release(std::uint32_t off) {
    Runtime::get().release(off);
}
std::byte* base() {
    return reinterpret_cast<std::byte*>(Runtime::get().base());
}
void sync() {
    Runtime::get().sync();
}
std::size_t memory_used() {
    return Runtime::get().memory_used();
}
void measure_peaks(double& gflops, double& dram_gbs, double& cache_gbs) {
    Runtime::get().measure_peaks(gflops, dram_gbs, cache_gbs);
}

#else

namespace {
[[noreturn]] void missing() {
    fail("igpu: mllib was built without the iGPU backend (run scripts/setup_toolchain.sh)");
}
}  // namespace

bool built() {
    return false;
}
bool available() {
    return false;
}
std::uint32_t allocate(std::size_t /*bytes*/) {
    missing();
}
void release(std::uint32_t /*off*/) {
}
std::byte* base() {
    missing();
}
void sync() {
}
std::size_t memory_used() {
    return 0;
}
void measure_peaks(double& gflops, double& dram_gbs, double& cache_gbs) {
    gflops = dram_gbs = cache_gbs = 0;
}

#endif

}  // namespace ml::igpu
