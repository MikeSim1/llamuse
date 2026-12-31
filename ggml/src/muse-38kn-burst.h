#pragma once

#include <cstdint>
#include "muse-38kn-rounds.h"

struct ggml_backend;
struct ggml_tensor;

namespace muse38kn_burst {
constexpr int rows = 8;
constexpr int total_rows = 2 * rows;
constexpr int max_rows = 64;
constexpr int max_suppressed = 128;

constexpr bool width_ok(int width) {
    return width == total_rows || width == 32 || width == max_rows;
}

constexpr int width_index(int width) {
    return width == total_rows ? 0 : width == 32 ? 1 : 2;
}

struct choices {
    int32_t next[rows];
    int32_t suppressed[max_suppressed];
    int n_suppressed;
    int offset = 0;
    int total = total_rows;
    const muse38kn_rounds::session * history = nullptr; // host driver only
};

inline bool linear(const int32_t * positions, unsigned width, int32_t prefix) {
    if (!positions || !width_ok(int(width)) || prefix < 0 || positions[0] != prefix) return false;
    for (unsigned i = 1; i < width; ++i) {
        if (int64_t(positions[i]) != int64_t(prefix) + i) return false;
    }
    return true;
}

class dispatch_policy {
    struct rate {
        double committed = 0;
        double time_us = 0;
        int samples = 0;
        int idle = 0;

        void observe(int tokens, int64_t elapsed) {
            const double keep = samples ? 0.75 : 0.0;
            committed = keep * committed + (1 - keep) * tokens;
            time_us = keep * time_us + (1 - keep) * double(elapsed);
            if (samples < 2) ++samples;
            idle = 0;
        }
    };
    struct context_band {
        rate baseline;
        rate burst;
    } bands[2][3];

public:
    bool prefer(int32_t position, bool diagnostic, int width = total_rows) const {
        if (!width_ok(width)) return false;
        if (diagnostic) return true;
        const auto & band = bands[position >= 8192][width_index(width)];
        if (!band.baseline.samples || band.baseline.idle >= 16) return false;
        if (band.burst.samples < 2 || band.burst.idle >= 16) return true;
        return band.burst.committed * band.baseline.time_us >
                1.025 * band.baseline.committed * band.burst.time_us;
    }

    void observe(int32_t position, bool burst, int tokens, int64_t elapsed, int width = total_rows) {
        if (!width_ok(width) || tokens < 1 || tokens > width || elapsed < 1) return;
        auto & band = bands[position >= 8192][width_index(width)];
        auto & used = burst ? band.burst : band.baseline;
        auto & other = burst ? band.baseline : band.burst;
        used.observe(tokens, elapsed);
        if (other.idle < 16) ++other.idle;
    }
};

using arm = bool (*)(ggml_backend *, const ggml_tensor *, const choices *);
using reset = void (*)();
using read = int (*)();
} // namespace muse38kn_burst
