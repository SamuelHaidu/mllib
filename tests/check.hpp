#pragma once
// Minimal test harness: CHECK records failures and keeps going; main returns non-zero.

#include <cmath>
#include <cstdio>

namespace mltest {
inline int failures = 0;
}

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            ++mltest::failures;                                                           \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol)                         \
    do {                                              \
        const double va_ = (a), vb_ = (b);            \
        if (!(std::fabs(va_ - vb_) <= (tol))) {       \
            std::fprintf(                             \
                stderr,                               \
                "%s:%d: %s = %g, %s = %g (tol %g)\n", \
                __FILE__,                             \
                __LINE__,                             \
                #a,                                   \
                va_,                                  \
                #b,                                   \
                vb_,                                  \
                static_cast<double>(tol)              \
            );                                        \
            ++mltest::failures;                       \
        }                                             \
    } while (0)

#define TEST_MAIN_END()                                      \
    std::printf("%s\n", mltest::failures ? "FAILED" : "OK"); \
    return mltest::failures ? 1 : 0
