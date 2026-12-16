#include "platform.hpp"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
// After the other two.
#include <windows.h>
#else
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <utility>

#include "ml/base.hpp"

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

// ---- sockets: the same calls on every OS, up to a few names and types --------------------------

namespace {
#ifdef _WIN32
using Native                      = SOCKET;
using Count                       = int;
constexpr int           kNoSignal = 0;
constexpr std::intptr_t kClosed   = static_cast<std::intptr_t>(INVALID_SOCKET);

void start_sockets() {
    static const int status = [] {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data);
    }();
    ML_CHECK(status == 0, "WSAStartup failed");
}
void close_native(Native s) {
    closesocket(s);
}
void set_timeout(Native s, int seconds) {
    const DWORD ms = static_cast<DWORD>(seconds) * 1000;
    for (const int side : {SO_RCVTIMEO, SO_SNDTIMEO}) {
        setsockopt(s, SOL_SOCKET, side, reinterpret_cast<const char*>(&ms), sizeof ms);
    }
}
// Windows lets two programs share a port unless one of them asks for it alone.
constexpr int kOwnPort = SO_EXCLUSIVEADDRUSE;
#else
using Native                      = int;
using Count                       = std::size_t;
constexpr int           kNoSignal = MSG_NOSIGNAL;  // a closed connection is an error, no signal
constexpr std::intptr_t kClosed   = -1;

void start_sockets() {
}
void close_native(Native s) {
    close(s);
}
void set_timeout(Native s, int seconds) {
    const timeval t{.tv_sec = seconds, .tv_usec = 0};
    for (const int side : {SO_RCVTIMEO, SO_SNDTIMEO}) {
        setsockopt(s, SOL_SOCKET, side, &t, sizeof t);
    }
}
constexpr int kOwnPort = SO_REUSEADDR;  // a restarted server gets its port back at once
#endif

Native native(std::intptr_t handle) {
    return static_cast<Native>(handle);
}
// recv and send count in int on Windows, in size_t elsewhere.
Count chunk(std::size_t bytes) {
    return static_cast<Count>(std::min<std::size_t>(bytes, 1 << 20));
}
void switch_on(Native s, int level, int option) {
    const int on = 1;
    setsockopt(s, level, option, reinterpret_cast<const char*>(&on), sizeof on);
}
}  // namespace

Socket Socket::listen(const std::string& host, int port) {
    start_sockets();
    const std::string where = host + ":" + std::to_string(port);
    addrinfo          hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_NUMERICHOST | AI_NUMERICSERV;
    addrinfo* a       = nullptr;
    ML_CHECK(
        port > 0 && port < 65536
            && getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &a) == 0,
        where + " is not a numeric address and port"
    );
    Socket s(static_cast<std::intptr_t>(socket(a->ai_family, a->ai_socktype, a->ai_protocol)));
    bool   ok = s.is_open();
    if (ok) {
        switch_on(native(s.handle_), SOL_SOCKET, kOwnPort);
        ok = bind(native(s.handle_), a->ai_addr, static_cast<socklen_t>(a->ai_addrlen)) == 0
             && ::listen(native(s.handle_), SOMAXCONN) == 0;
    }
    freeaddrinfo(a);
    ML_CHECK(ok, "cannot listen on " + where + " (is the port in use?)");
    return s;
}

Socket::Socket(Socket&& other) noexcept : handle_(std::exchange(other.handle_, kClosed)) {
}
Socket::~Socket() {
    if (is_open()) {
        close_native(native(handle_));
    }
}
bool Socket::is_open() const {
    return handle_ != kClosed;
}

Socket Socket::accept(int timeout_seconds) const {
    Socket s(static_cast<std::intptr_t>(::accept(native(handle_), nullptr, nullptr)));
    if (s.is_open()) {
        set_timeout(native(s.handle_), timeout_seconds);
        switch_on(native(s.handle_), IPPROTO_TCP, TCP_NODELAY);  // single tokens go out at once
    }
    return s;
}

std::size_t Socket::read(char* data, std::size_t size) const {
    const auto n = recv(native(handle_), data, chunk(size), 0);
    return n > 0 ? static_cast<std::size_t>(n) : 0;
}

bool Socket::write(std::string_view data) const {
    while (!data.empty()) {
        const auto n = send(native(handle_), data.data(), chunk(data.size()), kNoSignal);
        if (n <= 0) {
            return false;
        }
        data.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
}

}  // namespace ml::platform
