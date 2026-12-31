#pragma once
#include "muse-38g.h"
#include "../muse-fastpp.h"
#include <cstdlib>
#include <cstring>

namespace muse_38f {

inline bool enabled() {
    static const bool selected = [] {
        const char * value = std::getenv("MUSE_38F_GSQ");
        if (!value || std::strcmp(value, "1") != 0 || std::getenv("MUSE_IW")) return false;
        const char * mode = std::getenv("MUSE_IM");
        const char * accel = std::getenv("MUSE_IQ2_ACCEL");
        // Match the reference IQ2_S warp counts for wide, narrow and down projections.
        constexpr int required = 2 | 16 | 64;
        return mode && std::strcmp(mode, "1") == 0 && accel && (std::atoi(accel) & required) == required;
    }();
    return selected;
}

constexpr bool supported_shape(int K, int M) {
    return (K == 6656 && (M == 19968 || M == 4096)) ||
           (M == 6656 && (K == 19968 || K == 4096));
}

constexpr bool verify_shape(int K, int M, int n) {
    return n >= 2 && n <= 16 && supported_shape(K, M);
}

inline bool prefill_width(int n) {
    // FastPP reuses the ordinary packed IQ and MMQ prompt kernels.
    // Keep 38f's direct verification dispatch for widths through 16.
    return (n == 64 || n == 128 || (n == 256 && muse38g::enabled("MUSE_38G_PREFILL"))) &&
           !muse_gsq_fastpp();
}

inline bool projection_width(int n) {
    return (n >= 2 && n <= 16) || prefill_width(n);
}

inline bool prefill_shape(int K, int M, int n) {
    return prefill_width(n) && supported_shape(K, M);
}

constexpr bool packed_kind(int kind) {
    return kind == 3 || kind == 5 || kind == 7;
}

} // namespace muse_38f
