#pragma once

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#define MUSE38J_POOL_HD __host__ __device__
#else
#define MUSE38J_POOL_HD
#endif

namespace muse38j_pool {

constexpr int narrow_width = 16;
constexpr int wide_width = 64;
constexpr int shortlist_values = 2 * wide_width + 1;
constexpr int narrow_values = narrow_width * (narrow_width + 1);
constexpr int marker_offset = narrow_values + wide_width * (wide_width + 1);
constexpr float active_marker = -3800.0f;
constexpr float anchor_wide_marker = -3801.0f;
constexpr float successor_wide_marker = -3802.0f;
constexpr float predecessor_wide_marker = -3803.0f;
constexpr float both_wide_marker = -3804.0f;
constexpr float uncertainty_margin = 0.75f;

inline bool flag(const char * name) {
    const char * value = std::getenv(name);
    return value && !std::strcmp(value, "1");
}

inline bool enabled() {
    return flag("MUSE_38J") && flag("MUSE_38J_POOL");
}

struct narrow_step {
    int candidate;
    bool uncertain;
};

MUSE38J_POOL_HD inline narrow_step walk_narrow(const float * logits) {
    int best = 0;
    float second = -FLT_MAX;
    bool finite = true;
    for (int j = 0; j < narrow_width; ++j) {
        finite = finite && logits[j] >= -FLT_MAX && logits[j] <= FLT_MAX;
        if (j != 0 && logits[j] > logits[best]) {
            second = logits[best];
            best = j;
        } else if (j != 0 && logits[j] > second) {
            second = logits[j];
        }
    }
    return {best, finite && logits[best] - second <= uncertainty_margin};
}

struct row_layout {
    const float * ids;
    const float * scores;
    int width;
    int predecessors;
    bool extended;
};

MUSE38J_POOL_HD inline row_layout read_row(const float * row, int stride) {
    if (stride > marker_offset) {
        const auto marker = row[marker_offset];
        const auto * trailer = row + narrow_values;
        if (marker == anchor_wide_marker) {
            return {trailer, trailer + wide_width, wide_width, 1, true};
        }
        if (marker == successor_wide_marker) {
            return {trailer, trailer + wide_width, wide_width, narrow_width, true};
        }
        if (marker == predecessor_wide_marker) {
            return {trailer, trailer + narrow_width, narrow_width, wide_width, true};
        }
        if (marker == both_wide_marker) {
            return {trailer, trailer + wide_width, wide_width, wide_width, true};
        }
    }
    return {row, row + narrow_width, narrow_width, narrow_width, false};
}

MUSE38J_POOL_HD inline float row_marker(int width, int predecessors) {
    if (width == wide_width) {
        if (predecessors == 1) {
            return anchor_wide_marker;
        }
        return predecessors == wide_width ? both_wide_marker : successor_wide_marker;
    }
    return predecessors == wide_width ? predecessor_wide_marker : 0.0f;
}

struct round_metrics {
    int narrow = 0;
    int wide = 0;
    int predecessor_only = 0;
    bool active = false;
    bool valid = true;
};

inline round_metrics measure(const float * lattice, int stride, int rows) {
    round_metrics metrics;
    if (!lattice || stride <= marker_offset || rows <= 1 || lattice[marker_offset] != active_marker) {
        return metrics;
    }
    metrics.active = true;
    int previous_width = narrow_width;
    for (int depth = 1; depth < rows; ++depth) {
        const auto * row = lattice + depth * stride;
        const auto layout = read_row(row, stride);
        metrics.valid = metrics.valid && row[marker_offset] == row_marker(layout.width,
                depth == 1 ? 1 : previous_width);
        if (layout.extended) {
            metrics.valid = metrics.valid && layout.predecessors == (depth == 1 ? 1 : previous_width);
            const auto same_narrow = sizeof(float) * narrow_width;
            metrics.valid = metrics.valid && !std::memcmp(layout.ids, row, same_narrow);
            for (int i = 0; i < (depth == 1 ? 1 : narrow_width); ++i) {
                metrics.valid = metrics.valid && !std::memcmp(layout.scores + i * layout.width,
                        row + narrow_width + i * narrow_width, same_narrow);
            }
            for (int j = narrow_width; j < layout.width; ++j) {
                metrics.valid = metrics.valid && std::isfinite(layout.ids[j]) &&
                        layout.ids[j] >= 0.0f && layout.ids[j] == std::trunc(layout.ids[j]);
                for (int i = 0; i < j; ++i) {
                    metrics.valid = metrics.valid && layout.ids[i] != layout.ids[j];
                }
            }
            for (int i = 0; i < layout.predecessors * layout.width; ++i) {
                metrics.valid = metrics.valid && std::isfinite(layout.scores[i]);
            }
        }
        if (layout.width == wide_width) {
            ++metrics.wide;
        } else {
            ++metrics.narrow;
            metrics.predecessor_only += layout.extended;
        }
        previous_width = layout.width;
    }
    metrics.valid = metrics.valid && metrics.narrow + metrics.wide == rows - 1;
    return metrics;
}

} // namespace muse38j_pool

#undef MUSE38J_POOL_HD
