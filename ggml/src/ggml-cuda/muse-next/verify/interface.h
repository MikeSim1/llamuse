#pragma once
#include <cstddef>
#include <cstdint>
#include "muse-38j-recycle-wire.h"

struct ggml_backend;
struct ggml_tensor;

namespace muse_verify {
inline constexpr int max_rows = 32;
inline constexpr int max_path = 16;
inline constexpr int vocabulary = 202048;
inline constexpr int max_cache_tensors = 104;
inline constexpr int max_suppressed = 128;
struct tree {
    int size = 0;
    bool compact = false;
    bool device_commit = false;
    bool shadow_commit = false;
    bool recycle = false;
    int parent[max_rows]{};
    int32_t token[max_rows]{};
};
struct answer_path {
    int size = 0;
    int row[max_rows]{};
    int32_t token[max_rows]{};
    int32_t input[max_path]{};
    int32_t next_token = -1;
    bool deferred = false;
    bool committed = false;
    bool shadow_commit = false;
};
struct answer : answer_path {
    muse_recycle::top_row alternatives[max_rows]{};
};

struct commit_cache {
    const ggml_tensor * tensors[max_cache_tensors]{};
    int64_t slots[max_rows]{};
    size_t count = 0;
    bool mapped_invalidation = false;
};

struct commit_input {
    commit_cache cache[2];
    const int32_t * suppressed = nullptr;
    int32_t n_suppressed = 0;
    int width = 0;
    const void * vocab = nullptr;
    bool (*is_terminal)(const void *, int32_t) = nullptr;
};

struct commit_receipt {
    int32_t next_token = -1;
    uint8_t size = 0;
    uint8_t row[max_path]{};
    bool committed = false;
};
static_assert(sizeof(commit_receipt) <= 24);

using defer = bool (*)(ggml_backend *, const ggml_tensor *);
using defer_commit = bool (*)(ggml_backend *, const ggml_tensor *, const commit_input *);
using wants_commit = bool (*)();
using begin = uint64_t (*)(const tree *);
using end = void (*)(uint64_t);
using get = bool (*)(uint64_t, answer *);

inline bool valid_tree(const tree & plan) {
    if (plan.size < 1 || plan.size > max_rows || plan.parent[0] != -1) return false;
    int depth[max_rows]{};
    for (int i=0; i<plan.size; ++i) {
        if (plan.token[i]<0 || plan.token[i]>=vocabulary ||
            (i>0 && (plan.parent[i]<0 || plan.parent[i]>=i))) return false;
        if (i>0 && (depth[i]=1+depth[plan.parent[i]])>=max_path) return false;
    }
    return true;
}
inline bool validate(const tree & plan, const answer & out) {
    if (!valid_tree(plan) || out.size<1 || out.size>plan.size || out.size>max_path || out.deferred!=plan.compact) return false;
    if (out.committed && (!out.deferred || !plan.device_commit || plan.shadow_commit)) return false;
    if (out.shadow_commit && (!out.deferred || !plan.shadow_commit)) return false;
    int expected=0;
    for (int i=0; i<out.size; ++i) {
        if (expected<0 || out.row[i]!=expected || out.token[i]<0 || out.token[i]>=vocabulary)
            return false;
        if (out.deferred && out.input[i] != plan.token[expected]) return false;
        int next=-1;
        for (int j=expected+1; j<plan.size; ++j) {
            if (plan.parent[j]==expected && plan.token[j]==out.token[i]) {
                next=j;
                break;
            }
        }
        expected=next;
    }
    return expected<0 && (!out.deferred || out.next_token == out.token[out.size-1]);
}

inline void expand_receipt(const tree & plan, const commit_receipt & receipt, answer_path & out) {
    out = {};
    out.deferred = true;
    out.committed = receipt.committed;
    out.shadow_commit = plan.shadow_commit;
    if (receipt.size > max_path) return;
    for (int i = 0; i < receipt.size; ++i) {
        if (receipt.row[i] >= plan.size) return;
    }
    out.size = receipt.size;
    out.next_token = receipt.next_token;
    for (int i = 0; i < receipt.size; ++i) {
        out.row[i] = receipt.row[i];
        out.input[i] = plan.token[receipt.row[i]];
        out.token[i] = i+1 < receipt.size ? plan.token[receipt.row[i+1]] : receipt.next_token;
    }
}
}
