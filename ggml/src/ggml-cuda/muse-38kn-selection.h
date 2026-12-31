#pragma once

#include <cstdint>

namespace muse38kn_selection {

constexpr int max_selected = 128;
constexpr int max_progress = 16;
constexpr float minimum_cosine = 0.985f;

struct fingerprint {
    uint64_t request;
    uint64_t refresh_epoch;
    uint64_t evidence_epoch;
    const void * evidence;
    const void * values;
    const void * stream;
    int pages;
    int sinks;
    int recent;
    int take;
    int reserve;
    int evidence_stop;
    int batch;

    bool operator==(const fingerprint & o) const {
        return request == o.request && refresh_epoch == o.refresh_epoch && evidence_epoch == o.evidence_epoch &&
                evidence == o.evidence && values == o.values && stream == o.stream &&
                pages == o.pages && sinks == o.sinks && recent == o.recent && take == o.take &&
                reserve == o.reserve && evidence_stop == o.evidence_stop && batch == o.batch;
    }
};

struct cycle {
    fingerprint key{};
    int64_t generated = 0;

    int next(const fingerprint & current, int64_t committed) {
        const bool same = current.request && current.evidence && key == current &&
                committed > generated && committed - generated <= max_progress;
        const int progress = same ? int(committed - generated) : 0;
        key = current;
        generated = committed;
        return progress;
    }

    void reset() {
        key.request = 0;
    }

    void dirty(int first, int count, int page_rows) {
        // A rewrite of history invalidates the query-selected suffix even
        // when the write happens on an unselected page.
        const int first_mutable = (key.pages - key.recent)*page_rows;
        // Insertion into the mandatory recent range preserves membership.
        if (count < 0 || (count > 0 && first < first_mutable)) reset();
    }
};

#ifdef __CUDACC__
#define MUSE_38KN_SELECTION_HD __host__ __device__
#else
#define MUSE_38KN_SELECTION_HD
#endif

MUSE_38KN_SELECTION_HD inline bool ready(bool allowed, bool valid, bool reused_previous,
        int drifting_heads, int history, int previous_history, int first_recent, int max_rows) {
    return allowed && valid && !reused_previous && !drifting_heads &&
            history >= first_recent && history < max_rows &&
            history > previous_history && history - previous_history <= max_progress;
}

MUSE_38KN_SELECTION_HD inline bool valid_id(int rank, int page, int previous, int pages, int take,
        int sinks, int recent) {
    return page > previous && page >= 0 && page < pages &&
            (rank >= sinks || page == rank) &&
            (rank < take-recent || page == pages-take+rank);
}

#undef MUSE_38KN_SELECTION_HD
} // namespace muse38kn_selection
