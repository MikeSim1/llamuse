#pragma once

#include "muse-38i-selection.cuh"
#include "muse-38k-policy.h"
#include "muse-38kn-top-k.cuh"

namespace muse38kn_selection {

// Both scores use the parent ranking, including its newest-page tie break.
// Once a threshold is known, a scan emits the selected IDs in physical order.
template<int items, bool protect>
static __global__ void select_bounded(const uint64_t * scores, int32_t * out, int n_pages, int take, int reserve,
        const float * evidence, int evidence_stop, int sinks, const cuda_state * exact) {
    const int thread = int(threadIdx.x);
    if (exact && exact->skip) {
        if (thread < take) out[thread] = exact->ids[thread];
        return;
    }

    using scan = cub::BlockScan<int, muse38kn_top_k::threads>;
    __shared__ union {
        muse38kn_top_k::scratch select;
        typename scan::TempStorage offsets;
    } scratch;

    uint64_t keys[items];
    [[maybe_unused]] uint64_t protected_floor = 0;
    if constexpr (protect) {
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const int page = thread*items + i;
            const float mass = page >= sinks && page < evidence_stop ? evidence[page] : 0.0f;
            keys[i] = isfinite(mass) && mass > 0.0f ? muse38k::packed(__float_as_uint(mass), page) : 0;
        }
        protected_floor = muse38kn_top_k::threshold(keys, reserve, scratch.select);
    }
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int page = thread*items + i;
        bool pinned = false;
        if constexpr (protect) pinned = keys[i] && keys[i] >= protected_floor;
        keys[i] = pinned ? muse38k::packed(0xffffffffu, page) : (page < n_pages ? scores[page] : 0);
    }

    const uint64_t floor = muse38kn_top_k::threshold(keys, take, scratch.select);
    int choose[items], offset[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        choose[i] = keys[i] && keys[i] >= floor;
    }
    scan(scratch.offsets).ExclusiveSum(choose, offset);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        if (choose[i]) out[offset[i]] = thread*items + i;
    }
}

} // namespace muse38kn_selection
