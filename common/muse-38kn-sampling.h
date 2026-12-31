#pragma once

#include "../ggml/src/muse-38kn-sampling-wire.h"
#include <algorithm>

struct common_sampler;
struct llama_vocab;

namespace muse38kn_sampling {

inline bool build_penalty_counts(plan & p, const int32_t * history, int size, int window) {
    if (!history || p.width < 1 || p.width > max_rows || size < 0 || size > window ||
            window < 1 || window > max_penalties) return false;
    for (int row = 1; row < p.width; ++row) {
        if (p.parent[row] < 0 || p.parent[row] >= row) return false;
    }
    for (int row = 0; row < p.width; ++row) {
        int32_t path[max_rows]{};
        int count = 0;
        for (int vertex = row; vertex > 0; vertex = p.parent[vertex]) path[count++] = p.token[vertex];

        int32_t sorted[max_penalties]{};
        int used = 0;
        const int skip = std::max(0, size + count - window);
        for (int i = skip; i < size; ++i) sorted[used++] = history[i];
        for (int i = std::max(0, skip-size); i < count; ++i) sorted[used++] = path[count-i-1];
        std::sort(sorted, sorted + used);

        auto & row_counts = p.penalties[row];
        row_counts = {};
        for (int i = 0; i < used; ++i) {
            if (sorted[i] < 0 || sorted[i] >= p.vocab) return false;
            if (row_counts.size == 0 || row_counts.ids[row_counts.size-1] != sorted[i]) {
                row_counts.ids[row_counts.size] = sorted[i];
                row_counts.counts[row_counts.size++] = 1;
            } else {
                ++row_counts.counts[row_counts.size-1];
            }
        }
    }
    return true;
}

bool configure(common_sampler * sampler, const llama_vocab * vocab, plan & p);

// The base distribution sampler consumes one draw per selected token. Reading
// a GPU receipt leaves the RNG untouched until the server accepts that receipt.
void advance(common_sampler * sampler, int count);

} // namespace muse38kn_sampling
