#pragma once

#include "../muse-38kn-sampling-math.h"
#include <cub/block/block_radix_sort.cuh>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif
#include <math_constants.h>

namespace muse38kn_sampling {

constexpr int threads = 128;
constexpr int items = 8;
constexpr int tile = threads * items;
using rank_key = uint64_t;
using sorter = cub::BlockRadixSort<rank_key, threads, items>;

inline int blocks(int vocab) {
    return (vocab + tile - 1) / tile;
}

inline size_t work_keys(const plan & p) {
    return static_cast<size_t>(blocks(p.vocab)) * (p.sampler.top_k + 1) * p.width;
}

static __device__ rank_key key_for(float score, uint32_t id) {
    if (!finite(score)) return 0;
    const uint32_t bits = __float_as_uint(score);
    const uint32_t order = bits ^ (bits >> 31 ? UINT32_MAX : 0x80000000U);
    return (uint64_t(order) << 32) | ~id;
}

static __device__ candidate unpack(rank_key key) {
    if (!key) return {-CUDART_INF_F, -1};
    const uint32_t order = uint32_t(key >> 32);
    const uint32_t bits = order ^ (order >> 31 ? 0x80000000U : UINT32_MAX);
    return {__uint_as_float(bits), int32_t(~uint32_t(key))};
}

static __global__ void rank_tiles(const plan * p, const float * logits, size_t stride,
                                  rank_key * output, int32_t * invalid) {
    const int tile_id = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int base = tile_id * tile;
    const int lane = int(threadIdx.x);
    const int keep = p->sampler.top_k + 1;
    logits += row * stride;
    __shared__ float adjusted[tile];
    __shared__ sorter::TempStorage sort;
    bool bad = false;
    for (int i = lane; i < tile; i += threads) {
        const int token = base + i;
        const float score = token < p->vocab ? logits[token] : -CUDART_INF_F;
        adjusted[i] = score;
        bad |= !finite(score) && score != -CUDART_INF_F;
    }
    __syncthreads();

    const auto & penalty = p->penalties[row];
    for (int i = lane; i < penalty.size; i += threads) {
        const int at = penalty.ids[i] - base;
        if (at >= 0 && at < tile) {
            adjusted[at] = penalize(adjusted[at], penalty.counts[i], p->sampler);
        }
    }
    __syncthreads();
    for (int i = lane; i < p->num_suppressed; i += threads) {
        const int at = p->suppressed[i] - base;
        if (at >= 0 && at < tile) adjusted[at] = -CUDART_INF_F;
    }
    __syncthreads();

    rank_key local[items];
    for (int i = 0; i < items; ++i) {
        const int index = lane * items + i;
        const float score = adjusted[index];
        bad |= !finite(score) && score != -CUDART_INF_F;
        local[i] = key_for(score, base + index);
    }
    if (__any_sync(0xffffffffU, bad) && lane % 32 == 0) atomicExch(invalid + row, 1);
    // A tied cutoff falls back to the host sampler, so the radix sort only
    // needs to order the 32 score bits.
    sorter(sort).SortDescendingBlockedToStriped(local, 32, 64);
    auto * ranked = output + (row * gridDim.x + tile_id) * keep;
    for (int j = lane, i = 0; j < keep; j += threads, ++i) ranked[j] = local[i];
}

static __global__ void merge_tiles(const rank_key * input, rank_key * output,
                                   int width, int group, int keep) {
    const int lane = int(threadIdx.x);
    const size_t first = static_cast<size_t>(blockIdx.x) * group * keep;
    input += static_cast<size_t>(blockIdx.y) * width;
    const int count = group * keep;
    __shared__ sorter::TempStorage sort;
    rank_key local[items];
    for (int i = 0; i < items; ++i) {
        const int j = lane * items + i;
        local[i] = j < count && first + j < size_t(width) ? input[first+j] : 0;
    }
    sorter(sort).SortDescendingBlockedToStriped(local, 32, 64);
    auto * ranked = output + (blockIdx.y * gridDim.x + blockIdx.x) * keep;
    for (int j = lane, i = 0; j < keep; j += threads, ++i) ranked[j] = local[i];
}

// Only the visited rows affect this round. An ambiguous unused sibling has
// no effect on the sampler or the selected path.
static __global__ void choose_rows(const plan * p, const rank_key * ranked,
                                    const int32_t * invalid, int32_t * samples) {
    const int row = int(blockIdx.x);
    if (invalid[row]) {
        samples[row] = -1;
        return;
    }
    const int keep = p->sampler.top_k + 1;
    candidate top[max_k+1];
    for (int i = 0; i < keep; ++i) top[i] = unpack(ranked[row * keep + i]);
    samples[row] = choose(top, p->sampler, p->race, p->key, p->pos + p->depth[row], p->uniform);
}

static __global__ void walk_rows(const plan * p, const int32_t * samples, receipt * answer) {
    walk(*p, samples, *answer);
}

inline cudaError_t launch(const plan & host, const plan * device, const float * logits,
                          size_t stride, rank_key * a, rank_key * b, int32_t * row_workspace,
                          receipt * answer, cudaStream_t stream) {
    const int keep = host.sampler.top_k + 1;
    int tiles = blocks(host.vocab);
    auto status = cudaMemsetAsync(row_workspace, 0, max_rows * sizeof(int32_t), stream);
    if (status != cudaSuccess) return status;
    rank_tiles<<<dim3(tiles, host.width), threads, 0, stream>>>(device, logits, stride, a, row_workspace);
    if ((status = cudaPeekAtLastError()) != cudaSuccess) return status;

    const int group = tile / keep;
    while (tiles > 1) {
        const int next = (tiles + group - 1) / group;
        merge_tiles<<<dim3(next, host.width), threads, 0, stream>>>(a, b, tiles * keep, group, keep);
        if ((status = cudaPeekAtLastError()) != cudaSuccess) return status;
        tiles = next;
        auto * swap = a;
        a = b;
        b = swap;
    }

    choose_rows<<<host.width, 1, 0, stream>>>(device, a, row_workspace, row_workspace + max_rows);
    if ((status = cudaPeekAtLastError()) != cudaSuccess) return status;
    walk_rows<<<1, 1, 0, stream>>>(device, row_workspace + max_rows, answer);
    return cudaPeekAtLastError();
}

} // namespace muse38kn_sampling
