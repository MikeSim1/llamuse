#pragma once

#include "muse-38kn-rounds.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

namespace muse38kn_rounds {

constexpr int renew_threads = 256;
constexpr int cache_ways = 8;
static_assert(capacity == 32 * cache_ways);

__host__ __device__ inline bool eligible_token(int32_t id) {
    return id >= 0 && id < vocabulary;
}

__host__ __device__ inline int cache_begin(int32_t id) {
    return int((uint32_t(id) * UINT32_C(2654435761)) >> 27) * cache_ways;
}

__device__ __forceinline__ int cached_row(const int32_t * tags, int32_t id) {
    if (!eligible_token(id)) return -1;
    const int first = cache_begin(id);
    for (int i = 0; i < cache_ways; ++i) {
        if (tags[first + i] == id) return first + i;
    }
    return -1;
}

// All 256 lanes of one CTA call this with the same table and staged input.
// The caller orders the CUDA node after the previous strict verifier and
// before the incoming stage's conditional gate. A negative bonus learns only.
__device__ __forceinline__ void renew(table * cache, float * ingress, int offset, int bonus, unsigned & run) {
    if (!cache || !ingress || blockDim.x != renew_threads || blockDim.y != 1 || blockDim.z != 1 ||
            blockIdx.x || blockIdx.y || blockIdx.z) return;

    const auto & plan = cache->plan;
    auto & result = cache->result;
    if (!plan.request || (plan.total != 16 && plan.total != 32 && plan.total != max_rows) ||
            offset < 0 || offset > plan.total - rows || offset % rows ||
            plan.size < 0 || plan.size > history_size) return;

    const int stage = offset / rows;
    const uint32_t bit = uint32_t{1} << stage;
    if (result.changed & bit) return;

    __shared__ int newest_match;
    __shared__ int source[rows];
    __shared__ int destination[rows];
    __shared__ int32_t next[rows];
    const int lane = threadIdx.x;
    if (lane == 0) newest_match = -1;
    __syncthreads();

    // History uses -1 for segment breaks and for any forbidden output token.
    // A candidate is usable only if every raw embedding is already cached.
    if (offset >= rows && run == 0 && eligible_token(bonus) &&
            eligible_token(result.inputs[offset - 3]) && eligible_token(result.inputs[offset - 2]) &&
            eligible_token(result.inputs[offset - 1])) {
        int newest = -1;
        for (int at = plan.size - rows - lane; at >= match; at -= renew_threads) {
            if (plan.history[at] != bonus ||
                    plan.history[at - 3] != result.inputs[offset - 3] ||
                    plan.history[at - 2] != result.inputs[offset - 2] ||
                    plan.history[at - 1] != result.inputs[offset - 1]) continue;
            bool available = true;
            for (int i = 0; i < rows && available; ++i) {
                available = cached_row(cache->tags, plan.history[at + i]) >= 0;
            }
            if (available) {
                newest = at;
                break;
            }
        }
        if (newest >= 0) atomicMax(&newest_match, newest);
    }
    __syncthreads();

    if (lane == 0) {
        for (int row = 0; row < rows; ++row) {
            next[row] = newest_match >= 0 ? plan.history[newest_match + row] : -1;
            source[row] = cached_row(cache->tags, next[row]);

            const auto id = plan.inputs[offset + row];
            bool repeated = false;
            for (int prior = 0; prior < row; ++prior) {
                repeated |= plan.inputs[offset + prior] == id;
            }
            destination[row] = !repeated ? cached_row(cache->tags, id) : -1;
        }

        // Reserve every hit before inserting misses. Up to eight incoming
        // rows fit in one set even if all of their exact ids collide.
        for (int row = 0; row < rows; ++row) {
            const int32_t id = plan.inputs[offset + row];
            if (destination[row] >= 0 || !eligible_token(id)) continue;
            bool repeated = false;
            for (int i = 0; i < row; ++i) repeated |= plan.inputs[offset + i] == id;
            if (repeated) continue;

            const int first = cache_begin(id);
            int best = -1;
            int best_cost = 3;
            for (int way = 0; way < cache_ways; ++way) {
                const int slot = first + (way + stage + row) % cache_ways;
                bool reserved = false;
                bool needed = false;
                for (int i = 0; i < rows; ++i) {
                    reserved |= destination[i] == slot;
                    needed |= source[i] == slot;
                }
                if (reserved) continue;

                const int cost = cache->tags[slot] < 0 ? 0 : needed ? 2 : 1;
                if (cost < best_cost) {
                    best = slot;
                    best_cost = cost;
                    if (cost == 0) break;
                }
            }
            destination[row] = best;
        }
    }
    __syncthreads();

    for (int col = lane; col < width; col += renew_threads) {
        float original[rows];
        float replacement[rows];
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            original[i] = destination[i] >= 0 ? ingress[i * width + col] : 0.f;
            replacement[i] = source[i] >= 0 ? cache->embedding[source[i]][col] : 0.f;
        }

        // Each lane owns a column in every row. All reads of that column
        // precede its writes, even when a source slot is also an eviction.
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            if (destination[i] >= 0) cache->embedding[destination[i]][col] = original[i];
            if (source[i] >= 0) ingress[i * width + col] = replacement[i];
        }
    }
    __syncthreads();

    if (lane == 0) {
        for (int i = 0; i < rows; ++i) {
            if (destination[i] >= 0) cache->tags[destination[i]] = plan.inputs[offset + i];
        }
        if (newest_match >= 0) {
            for (int i = 0; i < rows; ++i) result.inputs[offset + i] = next[i];
            result.source[stage] = newest_match;
            result.changed |= bit;
            run = 1;
        }
    }
}

} // namespace muse38kn_rounds
