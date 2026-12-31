#pragma once

#include "common.cuh"
#include "muse-38j-split-math.h"

#include <math_constants.h>

namespace muse38j_split {

constexpr int max_slots = 128;

// The state layout is [slot][query][head][maximum, denominator, numerator...].
static __global__ void merge(const float * states, float * output, int dv, int slots) {
    const int row = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const size_t stride = size_t(gridDim.x)*(dv + 2);
    const auto * state = states + size_t(row)*(dv + 2);
    __shared__ float weights[max_slots];
    __shared__ float normalizer;
    if (lane < WARP_SIZE) {
        float maximum = -CUDART_INF_F;
        for (int slot = lane; slot < slots; slot += WARP_SIZE) {
            const auto * tile = state + size_t(slot)*stride;
            if (tile[1] > 0.0f) maximum = fmaxf(maximum, tile[0]);
        }
        maximum = warp_reduce_max(maximum);

        float mass = 0.0f;
        for (int slot = lane; slot < slots; slot += WARP_SIZE) {
            const auto * tile = state + size_t(slot)*stride;
            const float weight = mass_scale(tile[0], tile[1], maximum);
            weights[slot] = weight;
            mass += weight*tile[1];
        }
        mass = warp_reduce_sum(mass);
        if (lane == 0) normalizer = inverse_mass(mass);
    }
    __syncthreads();

    if (lane < dv) {
        float numerator = 0.0f;
        for (int slot = 0; slot < slots; ++slot) {
            if (weights[slot] > 0.0f) {
                numerator = fmaf(weights[slot], state[size_t(slot)*stride + lane + 2], numerator);
            }
        }
        output[size_t(row)*dv + lane] = numerator*normalizer;
    }
}

} // namespace muse38j_split
