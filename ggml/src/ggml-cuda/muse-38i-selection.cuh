#pragma once

#include "muse-38i-selection.h"
#include "muse-38kn-selection.h"

namespace muse_selection {
struct device_state {
    float reference[query_heads*query_width];
    unsigned pages[maximum_pages/32];
    int reuse;
};

static __device__ __forceinline__ float cosine_head(const float * query, const float * reference, int lane,
        float * relative_norm_squared = nullptr) {
    float dot = 0.f, a2 = 0.f, b2 = 0.f;
#pragma unroll
    for (int i = lane; i < query_width; i += 32) {
        const float a = query[i];
        const float b = reference[i];
        dot = fmaf(a, b, dot);
        a2 = fmaf(a, a, a2);
        b2 = fmaf(b, b, b2);
    }
#pragma unroll
    for (int shift = 16; shift; shift /= 2) {
        dot += __shfl_down_sync(0xffffffffu, dot, shift);
        a2 += __shfl_down_sync(0xffffffffu, a2, shift);
        b2 += __shfl_down_sync(0xffffffffu, b2, shift);
    }
    if (relative_norm_squared) *relative_norm_squared = b2 > 0.f ? a2/b2 : 0.f;
    const float magnitude = sqrtf(a2)*sqrtf(b2);
    return isfinite(dot) && isfinite(magnitude) && magnitude > 1e-8f ? fminf(1.f, dot/magnitude) : -1.f;
}

// Compare all heads to the previous full sweep reference. Keep its
// direction stable across reuse rounds, rather than chasing slow drift.
static __global__ void compare(device_state * state, const float * query, int stride, bool allow_reuse) {
    if (!allow_reuse) {
        if (!threadIdx.x) state->reuse = 0;
        return;
    }
    constexpr int warps = 8;
    const int lane = int(threadIdx.x)%32;
    const int warp = int(threadIdx.x)/32;
    __shared__ float means[warps];
    __shared__ int drift[warps];
    float sum = 0.f;
    int bad = 0;
    for (int head = warp; head < query_heads; head += warps) {
        const float cosine = cosine_head(query + head*stride, state->reference + head*query_width, lane);
        if (!lane) {
            sum += cosine;
            bad += cosine < 0.65f;
        }
    }
    if (!lane) {
        means[warp] = sum;
        drift[warp] = bad;
    }
    __syncthreads();
    if (!threadIdx.x) {
        for (int i = 1; i < warps; ++i) {
            sum += means[i];
            bad += drift[i];
        }
        state->reuse = stable(sum/query_heads, bad);
    }
}

static __global__ void remember(device_state * state, const int32_t * ids, int take,
        const float * query, int head_stride) {
    if (threadIdx.x < maximum_pages/32) state->pages[threadIdx.x] = 0;
    if (!state->reuse) {
        for (int i = int(threadIdx.x); i < query_heads*query_width; i += int(blockDim.x)) {
            state->reference[i] = query[(i/query_width)*head_stride + i%query_width];
        }
    }
    __syncthreads();
    for (int i = int(threadIdx.x); i < take; i += int(blockDim.x)) {
        const int page = ids[i];
        if (page >= 0 && page < maximum_pages) atomicOr(&state->pages[page/32], 1u << (page%32));
    }
}
} // namespace muse_selection

namespace muse38kn_selection {

struct cuda_state {
    float reference[muse_selection::query_heads*muse_selection::query_width];
    int32_t ids[max_selected];
    int skip;
    int valid;
    int history;
};

// The compact tree descriptor gives the committed physical history length
// for root row zero, independently of the uncommitted sibling positions.
static __global__ void compare(cuda_state * state, const float * query, int stride, bool allow,
        const int32_t * tree, int pages, int recent, int progress) {
    const int history = tree[0], first_recent = (pages - recent)*muse_selection::page_rows;
    __shared__ bool check;
    if (!threadIdx.x) {
        check = allow && tree[1] == history &&
                ready(allow, state->valid, state->skip, 0, history, state->history,
                      first_recent, pages*muse_selection::page_rows) && history - state->history == progress;
        state->skip = 0;
    }
    __syncthreads();
    if (!check) return;
    const int lane = int(threadIdx.x) % 32, warp = int(threadIdx.x) / 32;
    int drifting_heads = 0;
    for (int h = warp; h < muse_selection::query_heads; h += 8) {
        float relative_norm_squared;
        const auto cosine = muse_selection::cosine_head(query + h*stride,
                state->reference + h*muse_selection::query_width, lane, &relative_norm_squared);
        if (!lane && (cosine < minimum_cosine || !(relative_norm_squared >= 0.81f && relative_norm_squared <= 1.21f))) {
            ++drifting_heads;
        }
    }
    const int drifting_warps = __syncthreads_count(drifting_heads != 0);
    if (!threadIdx.x) state->skip = drifting_warps == 0;
}

static __global__ void remember(cuda_state * state, const int32_t * ids, const float * query,
        int stride, const int32_t * tree, int pages, int take, int sinks, int recent) {
    if (state->skip) return;
    const int rank = int(threadIdx.x);
    const bool valid = rank >= take || valid_id(rank, ids[rank], rank ? ids[rank-1] : -1,
                                               pages, take, sinks, recent);
    const int invalid = __syncthreads_count(!valid);
    const int history = tree[0];
    if (!rank) {
        state->valid = !invalid && tree[1] == history && history >= (pages-recent)*muse_selection::page_rows &&
                       history < pages*muse_selection::page_rows;
        state->history = history;
    }
    if (invalid) return;
    if (rank < take) state->ids[rank] = ids[rank];
    for (int i = rank; i < muse_selection::query_heads*muse_selection::query_width; i += int(blockDim.x)) {
        state->reference[i] = query[(i/muse_selection::query_width)*stride + i%muse_selection::query_width];
    }
}

} // namespace muse38kn_selection
