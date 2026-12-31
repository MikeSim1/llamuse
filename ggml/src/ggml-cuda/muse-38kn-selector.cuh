#pragma once

#include "../muse-38kn.h"
#include "../muse-38kn-selector.h"
#include "convert.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda/atomic>

muse38kn::selector::cache_view ggml_cuda_muse_38kn_selector_cache(const ggml_tensor * src, int device);

namespace muse38kn::selector {
template<typename Weight, typename Output>
static __device__ __forceinline__ void read_row(
        const Weight * weights, cache_view cache, unsigned token, Output * output) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr unsigned locked = UINT32_MAX;
    const int lane = threadIdx.x & 31;
    if (!cache.tags) {
        for (int i = lane; i < rank; i += 32) {
            output[i] = ggml_cuda_cast<Output>(weights[size_t(token) * rank + i]);
        }
        return;
    }

    const unsigned slot = slot_for(token);
    const std::uint32_t requested = token + 1;
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> tag(cache.tags[slot]);
    std::uint32_t prior = 0;
    int reserved = 0;
    if (lane == 0) {
        prior = tag.load(cuda::memory_order_relaxed);
        reserved = prior != locked && tag.compare_exchange_strong(prior, locked,
                cuda::memory_order_acquire, cuda::memory_order_relaxed);
    }
    reserved = __shfl_sync(mask, reserved, 0);
    prior = __shfl_sync(mask, prior, 0);
    __syncwarp(mask);
    const bool hit = reserved && prior == requested;
    Weight * slot_rows = static_cast<Weight *>(cache.rows) + size_t(slot) * rank;
    const Weight * input = hit ? slot_rows : weights + size_t(token) * rank;
    #pragma unroll
    for (int i = lane; i < rank; i += 32) {
        const Weight value = input[i];
        if (reserved && !hit) {
            slot_rows[i] = value;
        }
        output[i] = ggml_cuda_cast<Output>(value);
    }
    // Publish only after every lane has completed its cached reads and writes.
    __syncwarp(mask);
    if (lane == 0 && reserved) {
        tag.store(requested, cuda::memory_order_release);
    }
}

template<typename Weight>
static __global__ void gather_rows(
        const Weight * weights, const int32_t * ids, cache_view cache, float * output,
        int64_t rows, int64_t vocabulary) {
    const int64_t row = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) {
        return;
    }
    const int32_t token = ids[row];
    if (token < 0 || token >= vocabulary) {
        for (int i = threadIdx.x & 31; i < rank; i += 32) {
            output[row * rank + i] = 0.f;
        }
        return;
    }
    read_row(weights, cache, token, output + row * rank);
}

inline bool try_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!muse38kn::enabled(12)) {
        return false;
    }
    const auto * weights = dst->src[0];
    const auto * ids = dst->src[1];
    if (dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(dst) ||
            !ggml_is_contiguous(ids) || !ggml_is_contiguous(weights) || !ggml_is_matrix(weights) ||
            weights->ne[0] != rank || weights->ne[1] >= UINT32_MAX - 1 ||
            ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->ne[0] <= 0 || ids->ne[0] > 4096 || dst->ne[0] != rank || dst->ne[1] != ids->ne[0]) {
        return false;
    }
    const cache_view cache = ggml_cuda_muse_38kn_selector_cache(weights, ctx.device);
    if (!cache.tags) {
        return false;
    }
    constexpr int threads = 128;
    const int blocks = int((ids->ne[0] + threads / 32 - 1) / (threads / 32));
    const auto * tokens = static_cast<const int32_t *>(ids->data);
    auto * output = static_cast<float *>(dst->data);
    switch (weights->type) {
        case GGML_TYPE_BF16:
            gather_rows<<<blocks, threads, 0, ctx.stream()>>>(
                    static_cast<const nv_bfloat16 *>(weights->data), tokens, cache, output,
                    ids->ne[0], weights->ne[1]);
            return true;
        case GGML_TYPE_F16:
            gather_rows<<<blocks, threads, 0, ctx.stream()>>>(
                    static_cast<const half *>(weights->data), tokens, cache, output,
                    ids->ne[0], weights->ne[1]);
            return true;
        case GGML_TYPE_F32:
            gather_rows<<<blocks, threads, 0, ctx.stream()>>>(
                    static_cast<const float *>(weights->data), tokens, cache, output,
                    ids->ne[0], weights->ne[1]);
            return true;
        default:
            return false;
    }
}
} // namespace muse38kn::selector
#endif
