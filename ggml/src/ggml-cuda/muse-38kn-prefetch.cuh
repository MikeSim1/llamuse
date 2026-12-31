#pragma once

#include "muse-38g-page-policy.h"

#ifdef __CUDACC__
#define MUSE_PREFETCH_HD __host__ __device__
#else
#define MUSE_PREFETCH_HD
#endif

namespace muse_lc_pages {

constexpr int prefetch_lanes = 4;

struct prefetch_move {
    int page = -1;
    int slot = -1;
};

MUSE_PREFETCH_HD inline prefetch_move predict_set(int set, int sets, const int * ids, int first, int end,
        const int * previous, int previous_count, const int * older, int older_count,
        int prefix_end, int recent_begin, int recent_end, int stop_page, dirty_range dirty, int * tags) {
    int victim = -1;
    for (int way = 0; way < ways; ++way) {
        const int slot = set * ways + way;
        const int key = tags[slot];
        if (key < 0) {
            victim = slot;
            break;
        }
        if (victim < 0 && find_page(ids, first, end, key) < 0 && find_page(previous, 0, previous_count, key) < 0) {
            victim = slot;
        }
    }
    if (victim < 0) return {};

    // Two consecutive selections predict that a temporarily omitted page
    // may be needed again. The current selection retains every demand slot.
    for (int i = previous_count - 1; i >= 0; --i) {
        const int key = previous[i];
        if (key < 0 || key >= stop_page || (key >= dirty.begin && key < dirty.end) ||
                hash_page(static_cast<unsigned>(key)) % static_cast<unsigned>(sets) != static_cast<unsigned>(set) ||
                !eligible(key, prefix_end, recent_begin, recent_end) ||
                find_page(older, 0, older_count, key) < 0 || find_page(ids, first, end, key) >= 0) continue;
        bool resident = false;
        for (int way = 0; way < ways; ++way) resident |= tags[set * ways + way] == key;
        if (!resident) {
            tags[victim] = key;
            return {key, victim};
        }
    }
    return {};
}

#ifdef __CUDACC__
static __global__ void plan_prefetch(int sets, const int * ids, int start, int stop, int prefix_end,
        int recent_begin, int recent_end, int stop_page, dirty_range dirty, int * tags, int * hand,
        int * previous, int previous_count, int * older, int older_count, page_move * moves,
        prefetch_move * prediction, int cursor) {
    const int set = threadIdx.x;
    if (set < sets) {
        plan_repeated_set(set, sets, ids, start, stop, prefix_end, recent_begin, recent_end,
                dirty, tags, hand, previous, previous_count, moves);
        const int lane = (set - cursor + sets) % sets;
        if (lane < prefetch_lanes) {
            prediction[lane] = older_count > 0 && stop_page > 0
                ? predict_set(set, sets, ids, start, stop, previous, previous_count, older, older_count,
                    prefix_end, recent_begin, recent_end, stop_page, dirty, tags)
                : prefetch_move{};
        }
    }
    __syncthreads();
    for (int i = set; i < previous_count; i += blockDim.x) older[i] = previous[i];
    for (int i = set; i < stop - start; i += blockDim.x) previous[i] = ids[start + i];
}

static __global__ void load_predicted_pages(const char * k, const char * v, int pitch,
        const prefetch_move * prediction, int slots, char * bank) {
    const auto move = prediction[blockIdx.x];
    if (move.slot < 0) return;
    const int index = int(blockIdx.y);
    const size_t page_bytes = size_t(page_rows) * pitch;
    const auto * source = reinterpret_cast<const uint4 *>((index ? v : k) + move.page * page_bytes);
    auto * dest = reinterpret_cast<uint4 *>(bank + (size_t(index) * slots + move.slot) * page_bytes);
    const int words = int(page_bytes / sizeof(uint4));
    for (int i = threadIdx.x; i < words; i += blockDim.x) dest[i] = source[i];
}
#endif
} // namespace muse_lc_pages

#undef MUSE_PREFETCH_HD
