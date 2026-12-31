#pragma once

#include "common.cuh"
#include "muse-38j-split-math.h"
#include "muse-38l-kv-policy.h"

namespace muse38l_kv {

// Return one maximum, denominator and unnormalized numerator per query/head.
static __global__ void collapse(const float * states, float * output, int slots) {
    const int row = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const size_t stride = size_t(gridDim.x)*state_width;
    const float * state = states + size_t(row)*state_width;
    float * result = output + size_t(row)*state_width;
    __shared__ float weights[remote_slots];
    if (lane < WARP_SIZE) {
        const float * tile = lane < slots ? state + size_t(lane)*stride : state;
        const bool used = lane < slots && tile[1] > 0.0f;
        const float maximum = warp_reduce_max(used ? tile[0] : -CUDART_INF_F);
        const float w = used ? muse38j_split::mass_scale(tile[0], tile[1], maximum) : 0.0f;
        const float mass = warp_reduce_sum(used ? w*tile[1] : 0.0f);
        if (lane < slots) weights[lane] = w;
        if (lane == 0) {
            result[0] = maximum;
            result[1] = mass;
        }
    }
    __syncthreads();
    if (lane < state_width-2) {
        float numerator = 0.0f;
        for (int slot = 0; slot < slots; ++slot) {
            if (weights[slot] > 0.0f) {
                numerator = fmaf(weights[slot], state[size_t(slot)*stride + lane + 2], numerator);
            }
        }
        result[lane + 2] = numerator;
    }
}

} // namespace muse38l_kv
