#pragma once
// The few things the C++ standard library does not cover. Every OS #ifdef lives in platform.cpp.

namespace ml::platform {

// True if stdout is an interactive terminal that understands ANSI escape codes.
bool stdout_is_terminal();

}  // namespace ml::platform
