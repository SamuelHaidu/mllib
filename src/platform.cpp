#include "platform.hpp"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace ml::platform {

#ifdef _WIN32
bool stdout_is_terminal() {
    const HANDLE out  = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD        mode = 0;
    // Fails when stdout is a file or a pipe. Consoles need ANSI escape codes switched on.
    return GetConsoleMode(out, &mode) != 0
           && SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
}
#else
bool stdout_is_terminal() {
    return isatty(STDOUT_FILENO) != 0;
}
#endif

}  // namespace ml::platform
