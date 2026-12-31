#pragma once

#ifdef __CUDACC__
#include <cub/block/block_radix_sort.cuh>
#include <cstdint>
#define MUSE_PAGE_HD __host__ __device__
#else
#define MUSE_PAGE_HD
#endif

namespace muse_lc_pages {

constexpr int page_rows = 256;
constexpr int ways = 4;
constexpr int max_pages = 4096;
constexpr int question_page_count = 64;

// The KV cache publishes dirty physical rows before reusing them.
struct dirty_range {
    int begin = max_pages;
    int end = 0;

    void mark(int first, int count) {
        if (count < 0) {
            begin = 0;
            end = max_pages;
        } else if (count > 0 && first < max_pages*page_rows) {
            const int lo = first > 0 ? first/page_rows : 0;
            const long long upper = (static_cast<long long>(first) + count + page_rows-1)/page_rows;
            const int hi = upper > max_pages ? max_pages : static_cast<int>(upper);
            if (lo >= hi) return;
            if (lo < begin) begin = lo;
            if (hi > end) end = hi;
        }
    }
};

struct page_move {
    int hit;
    int fill;
};

MUSE_PAGE_HD inline unsigned hash_page(unsigned key) {
    key ^= key >> 16;
    key *= 0x7feb352du;
    key ^= key >> 15;
    key *= 0x846ca68bu;
    return key ^ (key >> 16);
}

MUSE_PAGE_HD inline int find_page(const int * ids, int first, int end, int value) {
    int lo = first, hi = end;
    while (lo < hi) {
        const int mid = lo + (hi-lo)/2;
        if (ids[mid] >= 0 && ids[mid] < value) lo = mid+1;
        else hi = mid;
    }
    return lo < end && ids[lo] == value ? lo : -1;
}

MUSE_PAGE_HD inline bool eligible(int key, int prefix_end, int recent_begin, int recent_end) {
    const int row = key*page_rows;
    return row >= prefix_end && (row < recent_begin || row >= recent_end);
}

// One thread owns each set. Pages read by this invocation cannot be evicted
// until a later invocation. Distinct misses write independent cache slots.
MUSE_PAGE_HD inline void plan_set(int set, int sets, const int * ids, int first, int end,
        int prefix_end, int recent_begin, int recent_end, dirty_range dirty, int * tags, int * hand,
        page_move * moves) {
    int victims[ways];
    int n_victims = 0;
    int finger = hand[set];
    const int offset = set*ways;
    for (int i = 0; i < ways; ++i) {
        const int way = (finger+i)%ways;
        const int slot = offset+way;
        int key = tags[slot];
        if (key >= dirty.begin && key < dirty.end) key = tags[slot] = -1;
        const int at = key >= 0 && eligible(key, prefix_end, recent_begin, recent_end)
                ? find_page(ids, first, end, key) : -1;
        if (at >= 0) moves[at].hit = slot;
        else victims[n_victims++] = way;
    }
    for (int at = first, v = 0; at < end && v < n_victims; ++at) {
        const int key = ids[at];
        if (key < 0) break;
        if (hash_page(static_cast<unsigned>(key)) % static_cast<unsigned>(sets) != static_cast<unsigned>(set) ||
                !eligible(key, prefix_end, recent_begin, recent_end) || moves[at].hit >= 0) continue;
        const int way = victims[v++];
        moves[at].fill = offset+way;
        tags[offset+way] = key;
        hand[set] = (way+1)%ways;
    }
}

// 38i admits pages selected in two consecutive rounds. Seed an empty
// history on the first decode round. Unselected cached pages stay resident
// until a recurring candidate replaces them.
MUSE_PAGE_HD inline void plan_repeated_set(int set, int sets, const int * ids, int first, int end,
        int prefix_end, int recent_begin, int recent_end, dirty_range dirty, int * tags, int * hand,
        const int * previous, int previous_count, page_move * moves) {
    int empty[ways], cold[ways];
    int n_empty = 0, n_cold = 0;
    const int offset = set*ways;
    const int finger = hand[set];
    for (int i = 0; i < ways; ++i) {
        const int way = (finger+i)%ways;
        const int slot = offset+way;
        int key = tags[slot];
        if (key >= dirty.begin && key < dirty.end) key = tags[slot] = -1;
        if (key < 0) {
            empty[n_empty++] = way;
        } else {
            const int at = eligible(key, prefix_end, recent_begin, recent_end)
                    ? find_page(ids, first, end, key) : -1;
            if (at >= 0) moves[at].hit = slot;
            else cold[n_cold++] = way;
        }
    }
    int n = 0;
    for (int at = first; at < end && n < n_empty + n_cold; ++at) {
        const int key = ids[at];
        if (key < 0 || key >= max_pages) break;
        // Every device thread must check its set before reading moves.
        // Only that thread can write the page's hit and fill records.
        if (hash_page(static_cast<unsigned>(key)) % static_cast<unsigned>(sets) != static_cast<unsigned>(set) ||
                !eligible(key, prefix_end, recent_begin, recent_end) || moves[at].hit >= 0) continue;
        if (previous_count && find_page(previous, 0, previous_count, key) < 0) continue;
        const int way = n < n_empty ? empty[n] : cold[n-n_empty];
        ++n;
        moves[at].fill = offset+way;
        tags[offset+way] = key;
        hand[set] = (way+1)%ways;
    }
}

#ifdef __CUDACC__
static __global__ void plan_repeated_pages(int sets, const int * ids, int start, int stop, int prefix_end,
        int recent_begin, int recent_end, dirty_range dirty, int * tags, int * hand, int * previous,
        int previous_count, page_move * moves) {
    const int set = threadIdx.x;
    if (set < sets) {
        plan_repeated_set(set, sets, ids, start, stop, prefix_end, recent_begin, recent_end,
                dirty, tags, hand, previous, previous_count, moves);
    }
    __syncthreads();
    for (int i = set; i < stop-start; i += blockDim.x) previous[i] = ids[start+i];
}

static __global__ void plan_pages(int sets, const int * ids, int start, int stop, int prefix_end,
        int recent_begin, int recent_end, dirty_range dirty, int * tags, int * hand, page_move * moves) {
    const int set = threadIdx.x;
    if (set < sets)
        plan_set(set, sets, ids, start, stop, prefix_end, recent_begin, recent_end, dirty, tags, hand, moves);
}

// The observed attention mass is positive. Rank full historical pages before
// the first draft step, then replace these hints with actual decode selections.
static __global__ void ranked_question_pages(const float * mass, int begin, int end, int * selected) {
    constexpr int threads = 256;
    constexpr int items = max_pages/threads;
    using scan = cub::BlockRadixSort<uint64_t, threads, items>;
    __shared__ typename scan::TempStorage scratch;
    uint64_t keys[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int page = int(threadIdx.x)*items+i;
        const float score = page >= begin && page < end ? mass[page] : 0.0f;
        keys[i] = score > 0.0f && isfinite(score)
                ? (uint64_t(__float_as_uint(score)) << 32) | unsigned(max_pages-page)
                : 0;
    }
    scan(scratch).SortDescending(keys);
    if (threadIdx.x < question_page_count/items) {
#pragma unroll
        for (int i = 0; i < items; ++i)
            selected[int(threadIdx.x)*items+i] = keys[i] ? max_pages-int(unsigned(keys[i])) : -1;
    }
}

#endif

} // namespace muse_lc_pages

#undef MUSE_PAGE_HD
