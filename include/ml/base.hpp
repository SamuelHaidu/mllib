#pragma once
// Basic types shared by every module: errors, dtypes, devices, precision, RNG.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ml {

// Throws std::runtime_error. Every user-facing error goes through here.
[[noreturn]] void fail(const std::string& msg);

#define ML_CHECK(cond, msg)                                                                \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            ::ml::fail(                                                                    \
                std::string(__FILE_NAME__) + ":" + std::to_string(__LINE__) + ": " + (msg) \
            );                                                                             \
        }                                                                                  \
    } while (0)

enum class DType : std::uint8_t { F32, F16, I32, I8, U8 };

std::size_t dtype_size(DType t);
const char* dtype_name(DType t);  // safetensors names: "F32", "F16", "I32", "I8", "U8"
bool        dtype_from_name(std::string_view s, DType& out);

enum class DeviceKind : std::uint8_t { Cpu, IGpu };

struct Device {
    DeviceKind kind  = DeviceKind::Cpu;
    int        index = 0;

    static Device cpu() { return {DeviceKind::Cpu, 0}; }
    static Device igpu(int i = 0) { return {DeviceKind::IGpu, i}; }
    bool          operator==(const Device&) const = default;
};
std::string device_name(Device d);
Device      device_from_name(const std::string& name);  // "cpu" or "igpu"
bool        device_available(Device d);  // iGPU: backend built, GPU present, kernels built
// Bytes of GPU memory in use: live tensors plus the runtime's own buffers. Not tracked on the
// CPU (0). Constant from step to step once training has warmed up.
std::size_t device_memory_used(Device d);
// The most device_memory_used has been since the start or the last reset (as torch's
// max_memory_allocated): what the arena must hold, ML_IGPU_ARENA_MB included.
std::size_t device_memory_peak(Device d);
void        reset_device_memory_peak(Device d);

double monotonic_seconds();  // for measuring durations; the zero point is arbitrary

// xoshiro256** seeded by splitmix64: fast, reproducible, good enough for init and shuffles.
class Rng {
public:
    explicit Rng(std::uint64_t seed = 1);
    std::uint64_t next();
    std::uint64_t below(std::uint64_t n) { return next() % n; }  // n << 2^64: bias negligible
    double        uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    double        normal();  // Box-Muller

private:
    std::uint64_t s_[4]{};
};

}  // namespace ml
