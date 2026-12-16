#pragma once
// Glue between the core (Storage, Tensor) and the iGPU runtime. Always compiled; without the
// backend (ML_HAVE_IGPU undefined) every call fails with a clear message.

#include <cstddef>
#include <cstdint>

namespace ml::igpu {

bool          built();                      // compiled with the OpenCL backend
bool          available();                  // built, a GPU is present and the kernels exist
std::uint32_t allocate(std::size_t bytes);  // arena byte offset
void          release(std::uint32_t off);
void          shrink(std::uint32_t off, std::size_t bytes);  // frees all but the first bytes
std::byte*    base();         // host pointer of the arena (zero-copy)
void          sync();         // wait for queued GPU work (host reads / writes call this)
std::size_t   memory_used();  // bytes: live arena blocks + the job table
std::size_t   memory_peak();  // the most memory_used has been since the last reset
void          reset_memory_peak();
void          measure_peaks(double& gflops, double& dram_gbs, double& cache_gbs);

}  // namespace ml::igpu
