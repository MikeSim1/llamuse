#pragma once

#include "ggml-muse-38j.h"
#include "muse-38j-recycle-wire.h"
#include "src/muse-compact-access.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <vector>

namespace muse38j {

inline bool recycle_before(muse_recycle::item a, muse_recycle::item b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

inline void recycle_insert(muse_recycle::top_row & row, muse_recycle::item candidate) {
    constexpr int k = muse_recycle::top_k;
    if (row.count == k && !recycle_before(candidate, row.data[k - 1])) return;
    const int end = std::min(int(row.count), k - 1);
    int at = end;
    while (at > 0 && recycle_before(candidate, row.data[at - 1])) {
        row.data[at] = row.data[at - 1];
        --at;
    }
    row.data[at] = candidate;
    row.count = end + 1;
}

inline bool valid_recycle_row(const muse_recycle::top_row & row, int n_vocab) {
    if (row.count < 0 || row.count > muse_recycle::top_k) return false;
    for (int i = 0; i < row.count; ++i) {
        const auto item = row.data[i];
        if (item.id < 0 || item.id >= n_vocab || !std::isfinite(item.logit) ||
                (i > 0 && !recycle_before(row.data[i - 1], item))) return false;
        for (int j = 0; j < i; ++j) {
            if (row.data[j].id == item.id) return false;
        }
    }
    return true;
}

inline muse_recycle::top_row recycle_from_logits(const float * logits, int n_vocab) {
    muse_recycle::top_row top{};
    if (!logits) return top;
    for (int id = 0; id < n_vocab; ++id) {
        const float value = logits[id];
        if (std::isfinite(value)) {
            recycle_insert(top, {id, value});
        } else if (value != -std::numeric_limits<float>::infinity()) {
            return {};
        }
    }
    return top;
}

inline muse_recycle::top_row recycle_from_compact(const muse_compact::row & row, int n_vocab) {
    muse_recycle::top_row top{};
    if (row.count < muse_recycle::top_k || row.count > muse_compact::capacity) return top;
    for (int i = 0; i < row.count; ++i) {
        const auto item = row.data[i];
        if (item.id < 0 || item.id >= n_vocab || !std::isfinite(item.logit)) return {};
        recycle_insert(top, {item.id, item.logit});
    }
    return top;
}

inline bool same_recycle_row(const muse_recycle::top_row & a, const muse_recycle::top_row & b) {
    if (a.count != b.count) return false;
    for (int i = 0; i < a.count; ++i) {
        if (a.data[i].id != b.data[i].id || a.data[i].logit != b.data[i].logit) return false;
    }
    return true;
}

inline void validate_recycle_path(const int * rows, const int32_t * accepted, int size,
                                   const muse_recycle::top_row * alternatives) {
    if (!muse_recycle::validation()) return;
    for (int i = 0; i < size; ++i) {
        const auto & top = alternatives[rows[i]];
        GGML_ASSERT(top.count == 0 || top.data[0].id == accepted[i]);
    }
}

struct recycle_alternative {
    llama_token id = LLAMA_TOKEN_NULL;
    double prior = 0;
};

struct recycle_entry {
    llama_token predecessor = LLAMA_TOKEN_NULL;
    uint64_t observed = 0;
    int count = 0;
    recycle_alternative alternatives[muse_recycle::top_k - 1]{};
};

// An exact predecessor key keeps suggestions request-local and cheap to look
// up. Entries decay out after a bounded number of verified transitions.
class recycle_cache {
    static constexpr unsigned capacity = 256;
    static constexpr uint64_t lifetime = 64;
    static_assert(lifetime <= GGML_MUSE_38J_MAX_RECYCLE, "one observation can refresh at most one entry");
    static_assert(muse_recycle::top_k - 1 == GGML_MUSE_38J_RECYCLE_CHOICES, "matching recycle ABI");
    std::array<recycle_entry, capacity> entries{};
    uint64_t clock = 0;

    static unsigned index(llama_token id) {
        uint32_t key = uint32_t(id);
        key ^= key >> 16;
        key *= 0x7feb352du;
        key ^= key >> 15;
        return key & (capacity - 1);
    }

    bool live(const recycle_entry & entry) const {
        return entry.count > 0 && clock - entry.observed < lifetime;
    }

    static muse_recycle::top_row read_host(llama_context * ctx, int row, int n_vocab) {
        bool shadow = false;
        if (const auto * compact = llama_muse_candidates(ctx, row, &shadow)) {
            return recycle_from_compact(*compact, n_vocab);
        }
        return recycle_from_logits(llama_get_logits_ith(ctx, row), n_vocab);
    }

public:
    void clear() {
        entries.fill(recycle_entry{});
        clock = 0;
    }

    bool empty() const {
        return std::none_of(entries.begin(), entries.end(), [this](const auto & entry) { return live(entry); });
    }

    const recycle_entry * lookup(llama_token predecessor) const {
        if (predecessor < 0) return nullptr;
        const auto & entry = entries[index(predecessor)];
        return entry.predecessor == predecessor && live(entry) ? &entry : nullptr;
    }

    int snapshot(ggml_muse_38j_recycle_entry * out, int output_capacity) const {
        int count = 0;
        for (const auto & entry : entries) {
            if (!live(entry)) continue;
            if (!out || count >= output_capacity) return -1;
            auto & dst = out[count++];
            dst = {};
            dst.predecessor = entry.predecessor;
            dst.count = entry.count;
            for (int i = 0; i < entry.count; ++i) {
                dst.token[i] = entry.alternatives[i].id;
                dst.prior[i] = entry.alternatives[i].prior;
            }
        }
        return count;
    }

    void observe(llama_token predecessor, llama_token accepted, const muse_recycle::top_row & row, int n_vocab) {
        ++clock;
        if (predecessor < 0 || predecessor >= n_vocab || accepted < 0 || accepted >= n_vocab ||
                row.count <= 0 || !valid_recycle_row(row, n_vocab)) return;
        auto & entry = entries[index(predecessor)];
        entry = recycle_entry{};
        entry.predecessor = predecessor;
        entry.observed = clock;
        for (int i = 0; i < row.count && entry.count < muse_recycle::top_k - 1; ++i) {
            const auto item = row.data[i];
            const double gap = double(item.logit) - row.data[0].logit;
            if (item.id == accepted || gap < -8.0) continue;
            const double prior = 0.22 * std::exp(gap) / (1 + i);
            entry.alternatives[entry.count++] = {item.id, prior};
        }
    }

    template<std::size_t n>
    void observe_path(llama_context * ctx, const int (&path)[n], const llama_token (&input)[n],
                      const std::vector<int> & indices, const std::vector<llama_token> & accepted,
                      const muse_recycle::top_row (&device)[n], bool deferred) {
        if (!muse_recycle::enabled() || accepted.empty() || accepted.size() > n) return;
        const bool validate = muse_recycle::validation();

        for (std::size_t i = 0; i < accepted.size(); ++i) {
            const bool valid = path[i] >= 0 && std::size_t(path[i]) < n &&
                    std::size_t(path[i]) < indices.size() && indices[path[i]] >= 0 &&
                    (i == 0 ? path[i] == 0 : (input[i] == accepted[i - 1] && path[i] > path[i - 1]));
            if (validate) GGML_ASSERT(valid);
            if (!valid) return;
        }

        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const bool can_read_host = !deferred && !llama_muse_deferred_logits(ctx);
        std::size_t checked = 0;
        for (std::size_t i = 0; i < accepted.size(); ++i) {
            const int row = path[i];
            auto top = device[row];
            const bool valid = valid_recycle_row(top, n_vocab);
            if (validate && !valid) {
                GGML_ABORT("Muse 38j recycle top4 validation invalid receipt deferred=%d row=%d GPU_count=%d",
                        int(deferred), indices[row], top.count);
            }
            if (!valid) top = {};

            if (validate && (deferred || top.count > 0)) {
                // Use the original target scores, bypassing any compact host
                // result. The accessor restores just this output row as needed.
                const float * logits = llama_get_logits_ith(ctx, indices[row]);
                if (!logits) {
                    GGML_ABORT("Muse 38j recycle top4 validation missing reference deferred=%d row=%d",
                            int(deferred), indices[row]);
                }
                const auto reference = recycle_from_logits(logits, n_vocab);
                if (!same_recycle_row(top, reference)) {
                    GGML_ABORT("Muse 38j recycle top4 validation mismatch deferred=%d row=%d GPU_count=%d CPU_count=%d",
                            int(deferred), indices[row], top.count, reference.count);
                }
                checked += reference.count > 0;
            } else if (can_read_host && top.count == 0) {
                top = read_host(ctx, indices[row], n_vocab);
            }
            observe(input[i], accepted[i], top, n_vocab);
        }
        if (checked) {
            static thread_local bool reported[2]{};
            if (!reported[deferred]) {
                std::fprintf(stderr, "Muse 38j recycle top4 validated deferred=%d rows=%zu\n", int(deferred), checked);
                reported[deferred] = true;
            }
        }
    }
};
}
