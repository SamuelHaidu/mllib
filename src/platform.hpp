#pragma once
// The few things the C++ standard library does not cover. Every OS #ifdef lives in platform.cpp.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ml::platform {

// True if stdout is an interactive terminal that understands ANSI escape codes.
bool stdout_is_terminal();

// A TCP socket, closed at the end of its life.
class Socket {
public:
    // Waits for connections on a numeric address ("127.0.0.1", "::1", "0.0.0.0"). Throws.
    static Socket listen(const std::string& host, int port);

    Socket(Socket&& other) noexcept;
    ~Socket();
    Socket(const Socket&)            = delete;
    Socket& operator=(const Socket&) = delete;
    Socket& operator=(Socket&&)      = delete;

    // The next connection; its reads and writes give up after this many seconds.
    Socket      accept(int timeout_seconds) const;
    bool        is_open() const;
    std::size_t read(char* data, std::size_t size) const;  // 0 = closed, failed or timed out
    bool        write(std::string_view data) const;        // all of it

private:
    explicit Socket(std::intptr_t handle) : handle_(handle) {}
    std::intptr_t handle_;
};

}  // namespace ml::platform
