#pragma once

#include "llama-kv-cells.h"

namespace muse38j::draft {

inline constexpr uint32_t max_noise_rows = 16;
inline constexpr uint32_t reserved_rows = 256;

// Both DFlash2 noise passes use the same padded physical cache view. Regular
// allocation remains bounded by the scratch floor, and the mask excludes unused rows.
inline uint32_t noise_key_extent(uint32_t scratch_floor, uint32_t block_tokens, bool single_token_sequence) {
    return scratch_floor && single_token_sequence && (block_tokens == 8 || block_tokens == 16)
            ? scratch_floor + reserved_rows : 0;
}

// Temporarily hold sequence zero's primary noise suffix under an internal
// sequence ID. Both passes keep their original physical positions and data.
inline bool hold_primary(llama_kv_cells & cells, uint32_t scratch, llama_pos anchor, uint32_t n_tokens) {
    if (!scratch || anchor <= 0 || !n_tokens || n_tokens > max_noise_rows ||
            scratch > cells.size() || n_tokens > cells.size() - scratch ||
            cells.get_has_shift() || cells.seq_n_cells(1) != 0) {
        return false;
    }

    const auto & primary = cells.seq_pos_get(0);
    const auto first = primary.lower_bound({anchor, 0});
    if (first == primary.begin() || std::prev(first)->first != anchor - 1 ||
            std::distance(first, primary.end()) != n_tokens) {
        return false;
    }
    uint32_t count = 0;
    for (auto it = first; it != primary.end(); ++it, ++count) {
        if (it->first != anchor + llama_pos(count) || it->second >= scratch ||
                cells.seq_count(it->second) != 1 || !cells.is_empty(scratch + count)) {
            return false;
        }
    }
    for (auto it = first; it != primary.end();) {
        const auto row = (it++)->second;
        cells.seq_add(row, 1);
        cells.seq_rm(row, 0);
    }
    return true;
}

inline void release_primary(llama_kv_cells & cells, llama_pos anchor) {
    cells.seq_rm(0, anchor, std::numeric_limits<llama_pos>::max());
    const auto & held = cells.seq_pos_get(1);
    for (auto it = held.begin(); it != held.end();) {
        const auto row = (it++)->second;
        cells.seq_add(row, 0);
        cells.seq_rm(row, 1);
    }
}

} // namespace muse38j::draft

namespace muse38kn::pipeline {

inline bool scratch_range(llama_pos base, llama_pos next, int rows) {
    const int64_t gap = int64_t(next) - base;
    return base > 0 && gap > 0 && gap <= muse38j::draft::max_noise_rows &&
           (rows == 8 || rows == muse38j::draft::max_noise_rows) && int64_t(next) + rows <= INT32_MAX;
}

inline bool reserve(const llama_kv_cells & cells, uint32_t scratch, llama_pos base, llama_pos next, uint32_t rows) {
    if (!scratch || scratch > cells.size() || rows > cells.size() - scratch ||
            rows > muse38j::draft::max_noise_rows || !scratch_range(base, next, int(rows)) || cells.get_has_shift() ||
            cells.seq_n_cells(1) != 0 || cells.seq_pos_max(0) != base - 1) {
        return false;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        if (!cells.is_empty(scratch + i)) return false;
    }
    return true;
}

} // namespace muse38kn::pipeline
