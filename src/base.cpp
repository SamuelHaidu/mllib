#include "ml/base.hpp"

#include <array>
#include <chrono>
#include <numbers>
#include <stdexcept>

#include "igpu/backend.hpp"

namespace ml {

void fail(const std::string& msg) {
    throw std::runtime_error("ml: " + msg);
}

double monotonic_seconds() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

namespace {
struct DTypeInfo {
    DType       t;
    std::size_t size;
    const char* name;
};
constexpr std::array<DTypeInfo, 5> kDTypes{{
    {DType::F32, 4, "F32"},
    {DType::F16, 2, "F16"},
    {DType::I32, 4, "I32"},
    {DType::I8, 1, "I8"},
    {DType::U8, 1, "U8"},
}};
}  // namespace

std::size_t dtype_size(DType t) {
    return kDTypes[static_cast<std::size_t>(t)].size;
}
const char* dtype_name(DType t) {
    return kDTypes[static_cast<std::size_t>(t)].name;
}

bool dtype_from_name(std::string_view s, DType& out) {
    for (const DTypeInfo& d : kDTypes) {
        if (s == d.name) {
            out = d.t;
            return true;
        }
    }
    return false;
}

Device device_from_name(const std::string& name) {
    if (name == "cpu") {
        return Device::cpu();
    }
    if (name == "igpu") {
        return Device::igpu();
    }
    fail("unknown device '" + name + "' (cpu or igpu)");
}

bool device_available(Device d) {
    return d.kind == DeviceKind::Cpu || igpu::available();
}

std::size_t device_memory_used(Device d) {
    return d.kind == DeviceKind::Cpu ? 0 : igpu::memory_used();
}

std::size_t device_memory_peak(Device d) {
    return d.kind == DeviceKind::Cpu ? 0 : igpu::memory_peak();
}

void reset_device_memory_peak(Device d) {
    if (d.kind != DeviceKind::Cpu) {
        igpu::reset_memory_peak();
    }
}

std::string device_name(Device d) {
    return (d.kind == DeviceKind::Cpu ? "cpu:" : "igpu:") + std::to_string(d.index);
}

namespace {
std::uint64_t splitmix(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
std::uint64_t rotl(std::uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}
}  // namespace

Rng::Rng(std::uint64_t seed) {
    for (std::uint64_t& s : s_) {
        s = splitmix(seed);
    }
}

std::uint64_t Rng::next() {
    const std::uint64_t r = rotl(s_[1] * 5, 7) * 9;
    const std::uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return r;
}

double Rng::normal() {
    const double u1 = 1.0 - uniform();  // (0, 1]
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

}  // namespace ml
