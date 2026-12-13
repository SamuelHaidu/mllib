#pragma once

#include <string_view>

namespace ml::igpu {

// Contents of a kernel file compiled into the library ("ml.cl", "ml_gemm.bin", ...), empty if
// there is no such file. Generated at build time by cmake/embed.cmake.
std::string_view embedded(std::string_view name);

}  // namespace ml::igpu
