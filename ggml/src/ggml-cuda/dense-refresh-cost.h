#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace dense_attention {

struct refresh_round_work {
    int long_ops = 0;
    int sparse_ops = 0;

    bool admits(bool full) const {
        return long_ops > 0 && sparse_ops == (full ? 0 : long_ops);
    }
};

struct refresh_cost_model {
    static constexpr int max_width = 64;

    struct estimate {
        int64_t microseconds = 0;
        int samples = 0;

        void add(int64_t time) {
            if (samples) {
                time = std::clamp(time, microseconds/2, microseconds*2);
                microseconds += (time - microseconds)/4;
            } else {
                microseconds = time;
            }
            samples = std::min(samples + 1, 255);
        }
    };

    struct pair {
        estimate sparse;
        estimate full;
    };

    void record(int width, bool full, int64_t elapsed_us) {
        if (width < 1 || width > max_width || elapsed_us < 1 || elapsed_us > 10'000'000) return;
        auto & timing = estimates[width - 1];
        (full ? timing.full : timing.sparse).add(elapsed_us);
    }

    int64_t interval(int width, int64_t nominal) const {
        if (width < 1 || width > max_width) return nominal;
        const auto & timing = estimates[width - 1];
        if (timing.full.samples < 2 || timing.sparse.samples < 4) return nominal;
        const int64_t full = timing.full.microseconds;
        const int64_t sparse = timing.sparse.microseconds;
        if (full >= 2*sparse) return 2*nominal;
        if (4*full >= 5*sparse) return nominal + nominal/2;
        return nominal;
    }

    std::array<pair, max_width> estimates{};
};

} // namespace dense_attention
