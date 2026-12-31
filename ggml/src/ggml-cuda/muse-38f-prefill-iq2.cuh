#pragma once

#include "muse-38f-iq2.cuh"
#include "../muse-38kn-prefill.h"

namespace muse_38f {

constexpr int prefill_iq2_threads = 64;
using prefill_iq2_codes = uint32_t[8][4][32];

template<int Group>
__device__ __forceinline__ void prefill_iq2_decode(
        const uint32_t (&packed)[9], int lane, prefill_iq2_codes & decoded) {
    const bool odd = (lane & 1) != 0;
    const uint4 magnitudes = iq2_magnitudes<Group>(packed);
    const uint32_t code0 = iq2_code<2*Group>(packed);
    const uint32_t code1 = iq2_code<2*Group + 1>(packed);
    const uint32_t lo0 = muse_iq::signed4(magnitudes.x, code0 >> 10);
    const uint32_t lo1 = muse_iq::signed4(magnitudes.y, code1 >> 10);
    const uint32_t hi0 = muse_iq::signed4(magnitudes.z, code0 >> 14);
    const uint32_t hi1 = muse_iq::signed4(magnitudes.w, code1 >> 14);
    const uint32_t peer0 = __shfl_xor_sync(0xffffffffu, odd ? lo0 : hi0, 1);
    const uint32_t peer1 = __shfl_xor_sync(0xffffffffu, odd ? lo1 : hi1, 1);
    decoded[Group][0][lane] = odd ? peer0 : lo0;
    decoded[Group][1][lane] = odd ? peer1 : lo1;
    decoded[Group][2][lane] = odd ? hi0 : peer0;
    decoded[Group][3][lane] = odd ? hi1 : peer1;
}

template<int First, int Count = 4>
__device__ __forceinline__ void prefill_iq2_decode_groups(
        const uint32_t * tile, int lane, prefill_iq2_codes & decoded) {
    const int weight_lane = (lane & 28) + ((lane & 1) << 1) + ((lane & 2) >> 1);
    const auto * codes = reinterpret_cast<const uint4 *>(tile + 40) + weight_lane;
    // Groups 0 through 3 occupy words 0 through 4, and groups 4 through 7 occupy words 4 through 8.
    uint32_t packed[9] = {};
    if constexpr (First < 4) {
        const uint4 first = __ldcs(codes);
        packed[0] = first.x;
        packed[1] = first.y;
        packed[2] = first.z;
        packed[3] = first.w;
        packed[4] = __ldcs(reinterpret_cast<const uint32_t *>(codes + 32));
    } else {
        const uint4 second = __ldcs(codes + 32);
        packed[4] = second.x;
        packed[5] = second.y;
        packed[6] = second.z;
        packed[7] = second.w;
        packed[8] = __ldcs(tile + 296 + weight_lane);
    }
    prefill_iq2_decode<First + 0>(packed, lane, decoded);
    prefill_iq2_decode<First + 1>(packed, lane, decoded);
    if constexpr (Count == 4) {
        prefill_iq2_decode<First + 2>(packed, lane, decoded);
        prefill_iq2_decode<First + 3>(packed, lane, decoded);
    }
}

__device__ __forceinline__ void prefill_iq2_dot(
        uint4 weights, uint32_t q0, uint32_t q1, float scale0, float scale1,
        uint32_t scales0, uint32_t scales1, float (&dot)[4]) {
    const int4 lo = muse_iq::imul16(weights.x, weights.y, q0);
    const int4 hi = muse_iq::imul16(weights.z, weights.w, q1);
    const int low0 = 1 + 2*int(scales0 & 15u);
    const int low1 = 1 + 2*int(scales1 & 15u);
    const int high0 = 1 + 2*int((scales0 >> 4) & 15u);
    const int high1 = 1 + 2*int((scales1 >> 4) & 15u);
    dot[0] = fmaf(scale0, float(low0*lo.x + high0*hi.x), dot[0]);
    dot[1] = fmaf(scale1, float(low0*lo.y + high0*hi.y), dot[1]);
    dot[2] = fmaf(scale0, float(low1*lo.z + high1*hi.z), dot[2]);
    dot[3] = fmaf(scale1, float(low1*lo.w + high1*hi.w), dot[3]);
}

// Alternating shared buffers allow each K block to use one barrier.
template<int Warps = 2>
__device__ __forceinline__ void prefill_iq2_tile(
        const uint32_t * __restrict__ w, const uint32_t * __restrict__ x,
        float * __restrict__ y, int K, int N, int os, unsigned row_tile, unsigned token_tile,
        prefill_iq2_codes * shared) {
    static_assert(Warps == 2 || Warps == 4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    const int thread = lane & 3;
    const int blocks = K/256;
    const int row_base = row_tile*16;
    const int token_base = token_tile*(Warps*32) + warp*32;
    const int act_tile = Warps == 4 ? muse38kn::prefill::panel_tile(token_tile, warp) : token_tile;
    float accum[4][4] = {};

    for (int k = 0; k < blocks; ++k) {
        const uint32_t * tile = w + 328*(row_tile*blocks + k);
        auto & decoded = shared[k & 1];
        if constexpr (Warps == 4) {
            switch (warp) {
                case 0: prefill_iq2_decode_groups<0, 2>(tile, lane, decoded); break;
                case 1: prefill_iq2_decode_groups<2, 2>(tile, lane, decoded); break;
                case 2: prefill_iq2_decode_groups<4, 2>(tile, lane, decoded); break;
                case 3: prefill_iq2_decode_groups<6, 2>(tile, lane, decoded); break;
            }
        } else {
            if (warp == 0) {
                prefill_iq2_decode_groups<0>(tile, lane, decoded);
            } else {
                prefill_iq2_decode_groups<4>(tile, lane, decoded);
            }
        }
        const uint32_t base = __ldcs(tile + quad);
        const __half2_raw scale_bits = {uint16_t(base), uint16_t(base >> 16)};
        const float2 scale = __half22float2(__half2(scale_bits));
        const uint2 scales[2] = {
            __ldcs(reinterpret_cast<const uint2 *>(tile + 8) + quad),
            __ldcs(reinterpret_cast<const uint2 *>(tile + 24) + quad),
        };
        __syncthreads();

        float dot[4][4] = {};
        const uint32_t * activation = x + (act_tile*blocks + k)*8*576;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto & a = decoded[j];
            const uint4 weights = make_uint4(a[0][lane], a[1][lane], a[2][lane], a[3][lane]);
            const auto * panel = activation + j*576;
            const int shift = 8*(j & 3);
            const uint32_t scale0 = (j < 4 ? scales[0].x : scales[0].y) >> shift;
            const uint32_t scale1 = (j < 4 ? scales[1].x : scales[1].y) >> shift;
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int panel_pair = muse38kn::prefill::panel_pair(warp, pair);
                const uint4 q = reinterpret_cast<const uint4 *>(panel)[32*panel_pair + lane];
                const float4 d = reinterpret_cast<const float4 *>(panel + 512)[4*panel_pair + thread];
                prefill_iq2_dot(weights, q.x, q.y, d.x, d.y, scale0, scale1, dot[2*pair]);
                prefill_iq2_dot(weights, q.z, q.w, d.z, d.w, scale0, scale1, dot[2*pair + 1]);
            }
        }
        #pragma unroll
        for (int panel = 0; panel < 4; ++panel) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                accum[panel][i] = fmaf((i < 2 ? scale.x : scale.y)*0.125f, dot[panel][i], accum[panel][i]);
            }
        }
    }
    // A fused caller can reuse this tile's shared buffers immediately after the block returns.
    __syncthreads();
    #pragma unroll
    for (int panel = 0; panel < 4; ++panel) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = token_base + 8*panel + 2*thread + (i & 1);
            if (token < N) {
                y[token*os + row_base + quad + 8*(i/2)] = accum[panel][i];
            }
        }
    }
}

static __global__ void __launch_bounds__(prefill_iq2_threads, 8) prefill_iq2(
        const uint32_t * __restrict__ w, const uint32_t * __restrict__ x,
        float * __restrict__ y, int K, int N, int os) {
    __shared__ prefill_iq2_codes shared[2];
    prefill_iq2_tile(w, x, y, K, N, os, blockIdx.y, blockIdx.x, shared);
}

static __global__ void __launch_bounds__(muse38kn::prefill::threads_128_tile, 5) prefill_iq2_wide(
        const uint32_t * __restrict__ w, const uint32_t * __restrict__ x,
        float * __restrict__ y, int K, int N, int os) {
    __shared__ prefill_iq2_codes shared[2];
    prefill_iq2_tile<4>(w, x, y, K, N, os, blockIdx.y, blockIdx.x, shared);
}

} // namespace muse_38f
