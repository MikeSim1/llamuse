#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace muse_selection {
constexpr int query_heads = 32;
constexpr int query_width = 128;
constexpr int page_rows = 256;
constexpr int maximum_pages = 4096;
constexpr int refresh_tokens = 16;
constexpr int minimum_pages = 768;  // leave small contexts on full ranking
inline bool worth_reusing(int pages, int take) {
    return pages >= minimum_pages && pages <= maximum_pages && take > 0 && take <= pages/4;
}

struct cycle {
    uint64_t request = 0;
    uint64_t epoch = 0;
    int64_t start = 0;
    int64_t previous = 0;
    int pages = 0;
    int sinks = 0;
    int recent = 0;
    int take = 0;
    int reserve = 0;
    int evidence_stop = 0;
    int stripe = 0;

    bool next(uint64_t id, uint64_t refresh, int64_t generated, int n_pages, int n_sinks,
            int n_recent, int n_take, int n_reserve, int score_stop) {
        const bool ready = id != 0 && id == request && refresh == epoch &&
            generated > previous && generated - start <= refresh_tokens &&
            pages == n_pages && sinks == n_sinks && recent == n_recent &&
            take == n_take && reserve == n_reserve && evidence_stop == score_stop;
        if (ready) {
            previous = generated;
            // Progress by one challenger stripe per verification. Modulo
            // the token offset would get stuck on eight-token advances.
            stripe = (stripe + 1) & 7;
        } else {
            const int next_stripe = id == request ? stripe : 0;
            *this = {id, refresh, generated, generated, n_pages, n_sinks, n_recent, n_take, n_reserve, score_stop, next_stripe};
        }
        return ready;
    }

    void dirty(int first, int count) {
        if (count < 0 || (count > 0 && first < (pages - recent)*page_rows)) request = 0;
    }
};

#ifdef __CUDACC__
#define MUSE_SELECTION_HD __host__ __device__
#else
#define MUSE_SELECTION_HD
#endif

// Sparse candidates always include the previous selection. Independently
// scored challengers cover a rotating eighth of the other historical pages.
MUSE_SELECTION_HD inline bool candidate(int page, int stripe, unsigned bitmap_word) {
    return (bitmap_word & (1u << (page%32))) || page%8 == stripe;
}

// Reject a missing or unstable query reference. Normalization in the
// selector removes magnitude, so compare cosine per query head.
MUSE_SELECTION_HD inline bool stable(float mean_cosine, int drifting_heads) {
    return mean_cosine >= 0.85f && drifting_heads <= 4;
}

#undef MUSE_SELECTION_HD
} // namespace muse_selection
