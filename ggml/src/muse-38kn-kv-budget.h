#pragma once

#include <algorithm>
#include <cstddef>

namespace muse38kn_kv {
constexpr size_t mib = 1024 * 1024;
constexpr int rows_per_page = 256;
constexpr int full_layers = 13;
constexpr int max_cached_rows = 65536;
constexpr int bank_ways = 4;
constexpr size_t initial_reserve = 1536 * mib;
constexpr size_t mapped_reserve = 256 * mib;
constexpr size_t mapped_limit = 192 * mib;

struct placement {
    int recent_rows = 0;
    int historical_slots = 0;
};

struct borrowed_layout {
    int head_rows = 0;
    int recent_rows = 0;

    constexpr size_t recent_offset(size_t pitch) const {
        return size_t(head_rows) * pitch;
    }
};

struct recent_span {
    int slot;
    int rows;
};

constexpr recent_span ring_span(int initial, int end, int capacity) {
    const int slot = initial % capacity;
    return {slot, std::min(end - initial, capacity - slot)};
}

constexpr borrowed_layout split_prefix(int rows, int requested_recent) {
    constexpr int minimum_head = 16384;
    const int desired = std::clamp(requested_recent, 0, max_cached_rows / 4) * 2;
    const int room = std::min(rows / 4, rows - minimum_head);
    const int take = std::max(0, std::min(desired, room)) / rows_per_page * rows_per_page;
    return {rows - take, take};
}

constexpr int aligned_fit(int maximum, size_t room, size_t bytes_per_unit, int quantum) {
    if (maximum <= 0 || bytes_per_unit == 0 || quantum <= 0) return 0;
    const int fit = static_cast<int>(std::min<size_t>(maximum, room / bytes_per_unit));
    return fit / quantum * quantum;
}

constexpr int prefix_rows(int maximum, size_t free_bytes, size_t total_row_bytes) {
    return free_bytes <= initial_reserve ? 0 :
        aligned_fit(std::min(maximum, max_cached_rows), free_bytes - initial_reserve, total_row_bytes, rows_per_page);
}

constexpr placement mapped_budget(size_t free_bytes, size_t pitch, int recent_rows, int slots) {
    if (free_bytes <= mapped_reserve || !pitch || pitch > 272) return {};
    const size_t row_bytes = pitch * 2 * full_layers;
    const size_t slot_bytes = row_bytes * rows_per_page;
    const size_t room = std::min(mapped_limit, free_bytes - mapped_reserve);
    const int base_recent = std::clamp(recent_rows, 0, max_cached_rows);
    const int base_slots = std::clamp(slots, 0, max_cached_rows / rows_per_page / 2);

    // Most of the remaining VRAM can retain irregular history. Reserve a
    // smaller part for the recent ring, whose unpinned rows stay in RAM.
    const size_t recent_budget = base_slots ? room / 3 : room;
    const int recent_cap = std::min(max_cached_rows / 2, base_recent * 2);
    const int recent = aligned_fit(recent_cap, recent_budget, row_bytes, rows_per_page);
    const int bank_cap = std::min(max_cached_rows / rows_per_page / 2, base_slots * 2);
    const int bank = aligned_fit(bank_cap, room - size_t(recent) * row_bytes, slot_bytes, bank_ways);
    return {recent, bank};
}
} // namespace muse38kn_kv
