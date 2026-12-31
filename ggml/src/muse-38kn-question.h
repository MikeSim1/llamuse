#pragma once

#include "muse-38kn.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace muse38kn::question {

constexpr int narrow_rows = 8;
constexpr int wide = 32;

inline int width() {
    return enabled(21) ? wide : narrow_rows;
}

inline int window() {
    static const int value = [] {
        const char * raw = std::getenv("MUSE_LC_38C_OBSERVE");
        if (!raw || !*raw) return 48;
        char * end = nullptr;
        const long n = std::strtol(raw, &end, 10);
        return !*end && n >= narrow_rows && n <= 128 && n % narrow_rows == 0 ? int(n) : 48;
    }();
    return value;
}

// Keep the old 8-row boundaries if a request can only supply a partial tile.
inline int tile(int requested, int64_t remaining, int max_rows, int observe_window) {
    const int old = std::min(requested, narrow_rows);
    if (old <= 0 || remaining < requested || remaining > observe_window) return old;
    const int cap = std::min({requested, max_rows, wide});
    return std::max(old, cap - cap % narrow_rows);
}

#ifdef __CUDACC__
#define MUSE_38KN_ROW_FN __host__ __device__
#else
#define MUSE_38KN_ROW_FN
#endif

struct observed_rows {
    int rows = 0;
    int keep = 0;
    int full_groups = 0;
    int tail = 0;
    int tail_keep = 0;

    MUSE_38KN_ROW_FN int groups() const { return full_groups + (tail != 0); }
    MUSE_38KN_ROW_FN int count() const { return full_groups*keep + tail_keep; }
    MUSE_38KN_ROW_FN int group_size(int group) const { return group < full_groups ? keep : tail_keep; }
    MUSE_38KN_ROW_FN int query(int sample) const {
        return sample < full_groups*keep ?
            (sample/keep)*narrow_rows + narrow_rows-keep + sample%keep :
            rows-tail_keep + sample-full_groups*keep;
    }
};

inline observed_rows observe(int rows, int keep) {
    if (rows <= narrow_rows || rows > wide || keep < 1 || keep > narrow_rows) return {};
    const int tail = rows % narrow_rows;
    return {rows, keep, rows/narrow_rows, tail, std::min(keep, tail)};
}

struct staging_plan {
    int buffers = 0;
    int pages = 0;
};

inline staging_plan staging(size_t room, size_t page_bytes, int history_pages,
        bool async, bool triple) {
    if (!page_bytes || history_pages < 1) return {};
    const auto capacity = [&](int buffers) {
        return int(std::min<size_t>(256, room/page_bytes/buffers));
    };
    const int baseline_buffers = async ? 2 : 1;
    const int baseline_pages = capacity(baseline_buffers);
    if (async && triple && baseline_pages > 0) {
        const int triple_pages = capacity(3);
        if (triple_pages > 0 && 4*triple_pages >= 3*baseline_pages &&
                history_pages > 2*baseline_pages) return {3, triple_pages};
    }
    return {baseline_buffers, baseline_pages};
}

// Direct strips do not use a staging slot or replace its last read event.
template<class Resident, class Stage, class Compute>
inline void triple_strips(int strips, Resident is_resident, Stage stage, Compute compute) {
    constexpr int buffers = 3;
    bool recorded[buffers] = {};
    const auto enqueue = [&](int index) {
        const int slot = index % buffers;
        if (!is_resident(index)) stage(index, slot, recorded[slot]);
    };
    for (int i = 0; i < std::min(buffers, strips); ++i) enqueue(i);
    for (int i = 0; i < strips; ++i) {
        const int slot = i % buffers;
        const bool resident_strip = is_resident(i);
        compute(i, slot, resident_strip);
        if (!resident_strip) recorded[slot] = true;
        if (i + buffers < strips) enqueue(i + buffers);
    }
}

// Match the copy planner's prefix precedence. A strip that crosses the ring
// wrap or spans two copies still needs staging, even if all rows are resident.
inline const char * resident(const char * prefix, int prefix_end, const char * ring,
        int ring_rows, int ring_first, int ring_end, int first, int count, size_t stride) {
    if (first < 0 || count < 1 || stride == 0 || first > INT32_MAX - count) return nullptr;
    const int end = first + count;
    if (prefix && end <= prefix_end) return prefix + size_t(first)*stride;
    if (!ring || ring_rows <= 0 || first < ring_first || end > ring_end ||
            (prefix && first < prefix_end)) return nullptr;
    const int idx = first % ring_rows;
    return count <= ring_rows - idx ? ring + size_t(idx)*stride : nullptr;
}

#undef MUSE_38KN_ROW_FN

} // namespace muse38kn::question
