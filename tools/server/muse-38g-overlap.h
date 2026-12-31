#pragma once

#include "common.h"
#include "muse-38g.h"
#include "../../src/muse-38g-overlap-batch.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

extern "C" {
LLAMA_API bool muse_38g_overlap_prepare_batch(llama_batch_ext *, llama_pos, llama_token, int32_t);
LLAMA_API bool muse_38g_overlap_bind_batch(llama_batch_ext *, const llama_token *, int32_t);
}

namespace muse38g {

inline bool is_plain_tree_batch(const common_batch & original, llama_pos first, llama_token anchor) {
    if (first < 0 || original.size() == 0 || original.size() > 32 ||
            original.size() - 1 > std::numeric_limits<llama_pos>::max() - first ||
            original.tokens.front().id != anchor) {
        return false;
    }
    for (int32_t i = 0; i < original.size(); ++i) {
        const auto & token = original.tokens[i];
        if (token.id < 0 || token.pos[0] != first + i || token.seq_id != 0 ||
                !token.output || token.embd.data || token.state.data || !token.seq_ids_extra.empty() ||
                token.span || token.attn_scope || token.embd_row >= 0 || token.state_row >= 0) {
            return false;
        }
    }
    return true;
}

inline bool can_prepare_tree(llama_context * ctx, llama_pos first, int32_t count) {
    return ctx && first >= 0 && count > 0 && count <= 32 &&
           uint32_t(count) <= std::min(llama_n_batch(ctx), llama_n_ubatch(ctx)) &&
           uint64_t(first) + uint64_t(count) + 1 < llama_n_ctx(ctx);
}

inline llama_batch_ext_ptr build_wide_verify_batch(
        llama_context * ctx, const common_batch & original, const llama_token * ids, int32_t count) {
    if (!ids || count <= original.size() || original.size() <= 0 || (count != 24 && count != 32)) {
        return {};
    }
    const llama_pos first = original.tokens.front().pos[0];
    if (!can_prepare_tree(ctx, first, count) || !is_plain_tree_batch(original, first, ids[0])) {
        return {};
    }
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    if (!muse_38g_overlap_prepare_batch(batch.get(), first, ids[0], count) ||
            !muse_38g_overlap_bind_batch(batch.get(), ids, count)) {
        return {};
    }
    return batch;
}

class verify_batch_prep {
public:
    void arm(llama_context * ctx, int32_t wide_rows, bool allow_shorter = false) {
        ready = false;
        this->allow_shorter = allow_shorter;
        if (context != ctx) {
            prepared.reset();
            context = ctx;
        }
        wide = wide_rows == 24 || wide_rows == 32 ? wide_rows : 16;
    }

    static void enqueued(void * data, llama_pos first, llama_token anchor, int32_t rows) {
        auto & self = *static_cast<verify_batch_prep *>(data);
        if (!self.context || (rows != 8 && rows != 16)) {
            return;
        }
        const int32_t count = rows == 16 ? self.wide : rows;
        const int32_t reserved = can_prepare_tree(self.context, first, count) ? count : rows;
        if (!can_prepare_tree(self.context, first, reserved)) {
            return;
        }
        if (!self.prepared) {
            self.prepared.reset(llama_batch_ext_init(self.context));
        }
        self.first = first;
        self.anchor = anchor;
        self.rows = reserved;
        self.ready = muse_38g_overlap_prepare_batch(self.prepared.get(), first, anchor, reserved);
    }

    llama_batch_ext * take(const common_batch & original, const llama_token * ids, int32_t count) {
        if (!std::exchange(ready, false) || !ids || original.size() == 0 ||
                !accepts_prepared_width(rows, original.size(), count, allow_shorter) ||
                ids[0] != anchor || !is_plain_tree_batch(original, first, anchor)) {
            return nullptr;
        }
        return muse_38g_overlap_bind_batch(prepared.get(), ids, count) ? prepared.get() : nullptr;
    }

private:
    llama_context * context = nullptr;
    llama_batch_ext_ptr prepared;
    llama_pos first = 0;
    llama_token anchor = LLAMA_TOKEN_NULL;
    int32_t wide = 16;
    int32_t rows = 0;
    bool ready = false;
    bool allow_shorter = false;
};

} // namespace muse38g
