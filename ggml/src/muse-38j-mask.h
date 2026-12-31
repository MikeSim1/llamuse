#pragma once

#include "muse-38i-mask.h"

namespace muse38j {

// FLASH_ATTN_EXT src[9] holds a history length, physical rows in query
// order, and one inclusive ancestry bitmap per query.
constexpr int tree_mask_flag = 16;
constexpr uint16_t tree_drop = 0xfc00u;

inline bool tree_mask_enabled() {
    static const bool enabled = muse38i::mask_option("MUSE_38J") && muse38i::mask_option("MUSE_38J_MASK");
    return enabled;
}

inline bool validate_tree_mask() {
    static const bool enabled = tree_mask_enabled() && muse38i::mask_option("MUSE_38J_VALIDATE");
    return enabled;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int tree_mask_words(int width) {
    return 1 + 2*width;
}

inline bool plan_tree_mask(int32_t * desc, int width, int history, int keys,
                           const uint32_t * slots, const int * parents) {
    if ((width != 8 && width != 16) || history <= 0 || history > keys - width || parents[0] != -1) {
        return false;
    }
    desc[0] = history;
    for (int i = 0; i < width; ++i) {
        if (slots[i] < uint32_t(history) || slots[i] >= uint32_t(keys) || (i && (parents[i] < 0 || parents[i] >= i))) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (slots[j] == slots[i]) return false;
        }
        desc[1+i] = static_cast<int32_t>(slots[i]);
        desc[1+width+i] = int32_t(1u << i) | (i ? desc[1+width+parents[i]] : 0);
    }
    return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint16_t tree_mask_bits(const int32_t * desc, int width, int row, int query) {
    if (row < 0) return tree_drop;
    if (row < desc[0]) return 0;
    const uint32_t visible = uint32_t(desc[1+width+query]);
    for (int node = 0; node <= query; ++node) {
        if (desc[1+node] == row) return (visible & (1u << node)) ? 0 : tree_drop;
    }
    return tree_drop;
}

} // namespace muse38j
