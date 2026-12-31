#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace muse38l_kv {

constexpr int page_rows = 256;
constexpr int minimum_mirror_rows = 16*page_rows;
constexpr int remote_slots = 16;
constexpr int state_width = 128 + 2;
constexpr int layer_budget_shares = 16;
constexpr size_t mib = 1024*1024;

struct interval {
    int begin = 0;
    int end = 0;
    constexpr bool empty() const { return begin >= end; }
};

constexpr interval intersect(interval a, interval b) {
    return {std::max(a.begin, b.begin), std::min(a.end, b.end)};
}

inline bool inside(const void * ptr, const void * base, size_t size) {
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto first = reinterpret_cast<uintptr_t>(base);
    return address >= first && address-first < size;
}

struct coherence {
    interval allocation;
    interval dirty;
    int loaded_end = 0;

    explicit constexpr coherence(interval storage = {}) : allocation(storage), loaded_end(storage.begin) {}

    constexpr void invalidate(int first, int count) {
        if (count < 0) {
            loaded_end = allocation.begin;
            dirty = {};
        } else if (count > 0) {
            const auto active = int64_t(first) + count;
            const auto overlap = intersect({first, int(std::min(active, int64_t(loaded_end)))}, {allocation.begin, loaded_end});
            if (overlap.empty()) return;
            dirty = dirty.empty() ? overlap : interval{std::min(dirty.begin, overlap.begin), std::max(dirty.end, overlap.end)};
        }
    }

    constexpr interval changed(int stop) const {
        return intersect(dirty, {allocation.begin, stop});
    }

    constexpr interval growth(int stop) const {
        return {std::max(allocation.begin, loaded_end), std::min(allocation.end, stop)};
    }

    constexpr void commit(int stop) {
        const auto active = intersect(allocation, {allocation.begin, stop});
        loaded_end = std::max(loaded_end, active.end);
        if (!dirty.empty()) dirty.begin = std::max(dirty.begin, active.end);
    }
};

constexpr int budget_rows(size_t bytes, size_t row_pair_bytes, int available_rows) {
    if (row_pair_bytes == 0 || available_rows <= 0) return 0;
    const size_t pages = std::min(size_t(available_rows/page_rows),
        bytes/layer_budget_shares/row_pair_bytes/page_rows);
    return int(pages)*page_rows;
}

} // namespace muse38l_kv

