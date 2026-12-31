#pragma once
#include "llama-ext.h"
#include "llama-batch.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstring>
#include <limits>

// A topologically sorted group of temporary positions uses the ordinary
// one-sequence KV allocation. Only the attention mask and rotary positions
// see the tree. After sampling, pack the chosen path to the front. The usual
// sequence rollback trims all remaining locations in both contexts.
struct muse_branch_map {
    static constexpr int max_rows = 32;
    static constexpr int max_depth = 15;

    const llama_context * owner = nullptr;
    const llama_context * pending = nullptr;
    int width = 0;
    int parent[max_rows] = {};
    int depth[max_rows] = {};
    llama_pos position[max_rows] = {};
    int64_t slots[2][max_rows] = {};
    int ready = 0;

    void begin(const llama_context * ctx, const int * prev, int n, llama_pos start) {
        GGML_ASSERT(!owner && ctx && prev && (n == 8 || n == 16 || n == 24 || n == max_rows) &&
            start >= 0 && start <= std::numeric_limits<llama_pos>::max() - n);
        ready = 0;
        pending = nullptr;
        width = n;
        owner = ctx;
        for (int i=0;i<n;i++) {
            GGML_ASSERT(i==0 ? prev[i]==-1 : (prev[i]>=0 && prev[i]<i));
            parent[i]=prev[i];
            depth[i]=i ? depth[prev[i]]+1 : 0;
            GGML_ASSERT(depth[i] <= max_depth);
            position[i]=start+depth[i];
        }
    }
    void check(const llama_ubatch * batch) const {
        GGML_ASSERT(batch && (int)batch->n_tokens==width && batch->pos && batch->n_seqs_unq==1);
        for (int i=0;i<width;++i) GGML_ASSERT(batch->pos[i]==position[0]+i);
    }
    void set_positions(const llama_ubatch * batch, ggml_tensor * pos, int n) {
        check(batch);
        GGML_ASSERT(n==1 && pos && pos->type==GGML_TYPE_I32 && (int)ggml_nelements(pos)==width);
        ggml_backend_tensor_set(pos, position, 0, sizeof(position[0])*width);
        ready|=1;
    }
    void set_slots(const llama_ubatch * batch, int window, const ggml_tensor * indices, int64_t n_keys) {
        check(batch);
        GGML_ASSERT((window == 0 || window == 1) && indices && indices->type == GGML_TYPE_I64 &&
                    indices->ne[0] == width && ggml_backend_buffer_is_host(indices->buffer));
        auto * slot = slots[window];
        std::memcpy(slot, indices->data, width*sizeof(int64_t));
        for (int i = 0; i < width; ++i) {
            GGML_ASSERT(slot[i] >= 0 && slot[i] < n_keys);
            for (int j = 0; j < i; ++j) {
                GGML_ASSERT(slot[i] != slot[j]);
            }
        }
        ready |= 2 << window;
    }
    void set_mask(const llama_ubatch * batch, int window, const ggml_tensor * indices, ggml_tensor * mask) {
        check(batch);
        GGML_ASSERT(mask && mask->type==GGML_TYPE_F16 && mask->ne[1]>=width &&
            mask->ne[2]==1 && mask->ne[3]==1 && ggml_is_contiguous(mask) &&
            indices && indices->type==GGML_TYPE_I64 && indices->ne[0]==width &&
            ggml_backend_buffer_is_host(indices->buffer) && ggml_backend_buffer_is_host(mask->buffer));
        const int64_t n=mask->ne[0];
        set_slots(batch, window, indices, n);
        const auto * slot = slots[window];
        auto * data=static_cast<ggml_fp16_t *>(mask->data);
        // Reverse order keeps each original row alive for users of that depth.
        // The source mask includes SWA eviction and the whole preceding prompt.
        for(int i=width-1;i>=0;--i) {
            auto * dst=data+n*i;
            const auto * src=data+n*depth[i];
            if (dst!=src) std::memcpy(dst,src,n*sizeof(*dst));
            for (int j=0;j<width;++j) dst[slot[j]]=0xfc00u;
            for (int j=i;j>=0;j=parent[j]) dst[slot[j]]=0;
        }
    }
};
extern thread_local muse_branch_map muse_branches;
