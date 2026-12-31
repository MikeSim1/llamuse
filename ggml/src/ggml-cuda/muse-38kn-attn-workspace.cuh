#pragma once

#include "muse-38kn-arena.cuh"
#include "../muse-38kn.h"

namespace muse38kn_scratch {

class operation;
inline thread_local const operation * active = nullptr;

class operation {
public:
    operation(ggml_backend_cuda_context & ctx, const ggml_tensor * out, request plan) {
        if (!plan.shared) {
            return;
        }
        output_ = out->data;
        bytes_ = ggml_nbytes(out);
        tail_ = plan.tensor_tail;
        arena_ = &ctx.internal_async->muse_attention_arena;
        // Non-default graph streams and capture use the bounded in-tensor fallback.
        if (ctx.curr_stream_no == 0) {
            CUDA_CHECK(arena_->borrow(ctx.device, ctx.stream(), plan.workspace, storage_));
        }
        if (storage_) {
            capacity_ = plan.workspace;
            if (muse38kn::validate()) {
                GGML_ASSERT((uintptr_t(storage_) & 127u) == 0);
                static thread_local size_t largest = 0;
                if (capacity_ > largest) {
                    largest = capacity_;
                    GGML_LOG_INFO("Muse 38k-next: shared attention workspace capacity=%zu bytes\n", capacity_);
                }
            }
        }
        previous_ = active;
        active = this;
    }

    ~operation() {
        if (!arena_) {
            return;
        }
        active = previous_;
        if (storage_) {
            arena_->release();
        }
    }

    operation(const operation &) = delete;
    operation & operator=(const operation &) = delete;

    bool matches(const ggml_tensor * out) const {
        return out->data == output_ && ggml_nbytes(out) == bytes_;
    }

    bool shared() const {
        return storage_ != nullptr;
    }

    char * region(size_t bytes) const {
        if (storage_ && bytes <= capacity_) {
            return storage_;
        }
        return bytes <= tail_ ? static_cast<char *>(output_) + bytes_ : nullptr;
    }

private:
    const operation * previous_ = nullptr;
    muse38kn_scratch::arena * arena_ = nullptr;
    void * output_ = nullptr;
    char * storage_ = nullptr;
    size_t bytes_ = 0;
    size_t capacity_ = 0;
    size_t tail_ = 0;
};

static bool shared(const ggml_tensor * out) {
    return active && active->matches(out) && active->shared();
}

static char * region(const ggml_tensor * out, size_t bytes) {
    if (active && active->matches(out)) {
        return active->region(bytes);
    }
    return static_cast<char *>(out->data) + ggml_nbytes(out);
}

} // namespace muse38kn_scratch
