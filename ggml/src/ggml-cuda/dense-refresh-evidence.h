#pragma once

#include <algorithm>
#include <cmath>

namespace dense_attention {

// Refresh observations use mean attention mass across the heads of one query.
inline bool valid_refresh_mass(const float * mass, int pages) {
    if (!mass || pages <= 0) return false;
    double total = 0.0;
    for (int i = 0; i < pages; ++i) {
        if (!std::isfinite(mass[i]) || mass[i] < 0.0f) return false;
        total += mass[i];
    }
    return std::abs(total - 1.0) <= 0.01;
}

inline bool similar_refresh_mass(const float * before, int before_pages, const float * after, int after_pages) {
    if (!before || !after || before_pages <= 0 || after_pages < before_pages || after_pages - before_pages > 2) return false;
    double distance = 0.0;
    for (int i = 0; i < after_pages; ++i) {
        distance += std::abs(double(after[i]) - (i < before_pages ? before[i] : 0.0));
    }
    return distance <= 0.15;
}

// Aggregate distance can hide a drop in one high-salience page.
inline bool stable_retrieval_pages(const float * before, int before_pages, const float * after, int after_pages) {
    if (!before || !after || before_pages <= 0 || before_pages > after_pages) return false;
    const float peak = *std::max_element(before, before + before_pages);
    if (peak <= 0.0f) return false;
    for (int page = 0; page < before_pages; ++page) {
        if (before[page] >= 0.25f*peak && after[page] < 0.5f*before[page]) return false;
    }
    return true;
}

inline bool stable_refresh_coverage(int eligible, int complete, int similar) {
    return eligible > 0 && complete == eligible && similar == eligible;
}

inline bool touches_refresh_frontier(int frontier, int first, int count) {
    return count < 0 || (count > 0 && first < frontier);
}

inline int verified_refresh_frontier(int anchor, int batch, int logical_end, int physical_end, int width, int limit) {
    return anchor > 0 && logical_end == anchor && width == batch && width > 0 && width <= 64 &&
            physical_end >= logical_end && physical_end <= limit ? physical_end : 0;
}

} // namespace dense_attention
