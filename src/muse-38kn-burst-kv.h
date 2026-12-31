#pragma once

#include "llama-kv-cells.h"
#include "../ggml/src/muse-38kn-burst.h"
#include <algorithm>
#include <array>

namespace muse38kn_burst_kv {

// While preparing several ubatches, seq_pos_max includes tentative rows.
// Even if the GPU drops every later stage, the original anchor must still
// be able to see the same SWA history. Limit reclamation during planning.
class reservation {
    inline static thread_local const reservation * active = nullptr;
    const reservation * previous;
    const void * sliding;
    llama_pos first;
public:
    reservation(const void * sliding, llama_pos first)
        : previous(active), sliding(sliding), first(first) { active = this; }
    reservation(const reservation &) = delete;
    reservation & operator=(const reservation &) = delete;
    ~reservation() { active = previous; }

    static llama_pos limit(const void * bank, llama_seq_id seq, llama_pos next) {
        return active && active->sliding && bank == active->sliding && seq == 0 ?
                std::min(active->first, next) : next;
    }
};

// The physical slots can wrap, have holes or differ between banks. Resolve
// by logical position and reject shared, shifted, missing or duplicate rows.
struct mapping {
    std::array<uint32_t, muse38kn_burst::max_rows> index{};

    bool resolve(const llama_kv_cells & cells, llama_pos first, int count, const llama_token * expected) {
        const auto & seq = cells.seq_pos_get(0);
        auto it = seq.lower_bound({first, 0});
        for (int row = 0; row < count; ++row) {
            if (it == seq.end() || it->first != first + row) return false;
            const auto slot = it->second;
            if (slot >= cells.size() || cells.is_empty(slot) || cells.pos_get(slot) != first + row ||
                    cells.seq_count(slot) != 1 || !cells.seq_has(slot, 0) || cells.get_shift(slot) != 0 ||
                    cells.ext_get(slot).tok != expected[row]) return false;
            index[row] = slot;
            ++it;
        }
        return it == seq.end() || it->first >= first + count;
    }
};

template<class Dirty>
inline bool relabel(llama_kv_cells & base, llama_kv_cells & swa, llama_pos first, int count,
                    const llama_token * before, const llama_token * after, const Dirty & dirty) {
    using namespace muse38kn_burst;
    if (&base == &swa || !before || !after || first < 1 || count < 2 * rows || count > max_rows ||
            count % rows || first > 32768 - count) return false;
    for (int i = 0; i < count; ++i) {
        if (before[i] < 0 || before[i] >= muse38kn_rounds::vocabulary ||
                after[i] < 0 || after[i] >= muse38kn_rounds::vocabulary ||
                (i < rows && before[i] != after[i])) return false;
    }
    mapping global, sliding;
    if (!global.resolve(base, first, count, before) || !sliding.resolve(swa, first, count, before)) return false;
    // Update the actual evaluated input IDs, excluding the pending sampler
    // bonus. The usual sequence rollback removes any unaccepted suffix.
    for (int i = rows; i < count; ++i) {
        if (before[i] == after[i]) continue;
        const auto a = global.index[i];
        const auto b = sliding.index[i];
        auto full_ext = base.ext_get(a);
        auto swa_ext = swa.ext_get(b);
        full_ext.tok = swa_ext.tok = after[i];
        base.ext_set(a, full_ext);
        swa.ext_set(b, swa_ext);
        dirty(a, b);
    }
    return true;
}
} // namespace muse38kn_burst_kv
