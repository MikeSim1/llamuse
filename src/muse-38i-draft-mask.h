#pragma once

#include "muse-38i-draft-policy.h"

struct llama_kv_cache;
struct llama_context;

namespace muse38i::draft {

struct mask_hint {
    const llama_kv_cache * owner = nullptr;
    int first = -1;
    float history_bias = old_history_bias;
    llama_context * second = nullptr;
};

inline thread_local mask_hint active_hint;

inline mask_hint question_hint_for_cache(const llama_kv_cache * cache) {
    return active_hint.owner == cache ? active_hint : mask_hint{};
}

inline int question_start_for_cache(const llama_kv_cache * cache) {
    return question_hint_for_cache(cache).first;
}

inline bool second_for_context(const llama_context * ctx) {
    return ctx && active_hint.second == ctx;
}

} // namespace muse38i::draft
