#pragma once
#include "muse-38f-tile.cuh"

namespace muse_38f {

template<int Code>
__device__ __forceinline__ uint32_t iq2_code(const uint32_t (&packed)[9]) {
    constexpr int word = 18 * Code / 32;
    constexpr int shift = 18 * Code % 32;
    if constexpr (shift > 14) {
        return __funnelshift_r(packed[word], packed[word + 1], shift);
    } else {
        return packed[word] >> shift;
    }
}

template<int Group>
__device__ __forceinline__ uint4 iq2_magnitudes(const uint32_t (&packed)[9]) {
    const auto * table = reinterpret_cast<const unsigned long long *>(muse_iq::table2);
    const auto first = __ldg(table + (iq2_code<2 * Group>(packed) & 1023));
    const auto second = __ldg(table + (iq2_code<2 * Group + 1>(packed) & 1023));
    return make_uint4(uint32_t(first), uint32_t(second), uint32_t(first >> 32), uint32_t(second >> 32));
}

template<int Group, int NB>
__device__ __forceinline__ void iq2_group(const uint32_t (&packed)[9], uint4 magnitudes,
        const uint2 (&scales)[2], const uint32_t * x, int k, bool odd, float (&dot)[NB][4]) {
    static_assert(Group >= 0 && Group < 8);
    constexpr int shift = 8 * (Group & 3);
    const uint32_t scale0 = (Group < 4 ? scales[0].x : scales[0].y) >> shift;
    const uint32_t scale1 = (Group < 4 ? scales[1].x : scales[1].y) >> shift;
    const int low_scale[2] = {1 + 2 * int(scale0 & 15), 1 + 2 * int(scale1 & 15)};
    const int high_scale[2] = {1 + 2 * int((scale0 >> 4) & 15), 1 + 2 * int((scale1 >> 4) & 15)};

    uint4 activation;
    float4 activation_scale;
    load_x<NB>(x, k, Group, activation, activation_scale);
    [[maybe_unused]] uint4 next_magnitudes;
    if constexpr (Group + 1 < 8) {
        next_magnitudes = iq2_magnitudes<Group + 1>(packed);
    }

    const uint32_t code0 = iq2_code<2 * Group>(packed);
    const uint32_t code1 = iq2_code<2 * Group + 1>(packed);
    const uint32_t lo0 = muse_iq::signed4(magnitudes.x, code0 >> 10);
    const uint32_t lo1 = muse_iq::signed4(magnitudes.y, code1 >> 10);
    const uint32_t hi0 = muse_iq::signed4(magnitudes.z, code0 >> 14);
    const uint32_t hi1 = muse_iq::signed4(magnitudes.w, code1 >> 14);
    const uint32_t peer0 = __shfl_xor_sync(0xffffffffu, odd ? lo0 : hi0, 1);
    const uint32_t peer1 = __shfl_xor_sync(0xffffffffu, odd ? lo1 : hi1, 1);
    const uint32_t low0 = odd ? peer0 : lo0;
    const uint32_t low1 = odd ? peer1 : lo1;
    const uint32_t high0 = odd ? hi0 : peer0;
    const uint32_t high1 = odd ? hi1 : peer1;

    #pragma unroll
    for (int panel = 0; panel < NB; ++panel) {
        const int4 lhs = muse_iq::imul16(low0, low1, panel ? activation.z : activation.x);
        const int4 rhs = muse_iq::imul16(high0, high1, panel ? activation.w : activation.y);
        const int left[4] = {lhs.x, lhs.y, lhs.z, lhs.w};
        const int right[4] = {rhs.x, rhs.y, rhs.z, rhs.w};
        const float even = panel ? activation_scale.z : activation_scale.x;
        const float odd_scale = panel ? activation_scale.w : activation_scale.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int sum = low_scale[i / 2] * left[i] + high_scale[i / 2] * right[i];
            dot[panel][i] = fmaf(i & 1 ? odd_scale : even, float(sum), dot[panel][i]);
        }
    }
    if constexpr (Group + 1 < 8) {
        iq2_group<Group + 1, NB>(packed, next_magnitudes, scales, x, k, odd, dot);
    }
}

template<int W, int NB>
__device__ __forceinline__ void iq2_tile(const uint32_t * __restrict__ src,
        const uint32_t * __restrict__ x, float * __restrict__ out, int K, int N, int os, unsigned row_tile, int output_tile = -1) {
    static_assert(W == 1 || W == 2 || W == 4);
    static_assert(NB == 1 || NB == 2);
    const int warp = W == 1 ? 0 : threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    const bool odd = (lane & 1) != 0;
    const int weight_lane = (lane & 28) + ((lane & 1) << 1) + ((lane & 2) >> 1);
    const int blocks = K / 256;
    float acc[NB][4] = {};

    for (int k = warp; k < blocks; k += W) {
        const uint32_t * tile = src + 328 * (row_tile * blocks + k);
        const uint32_t base_scale = __ldcs(tile + quad);
        const __half2_raw scale_bits = {uint16_t(base_scale), uint16_t(base_scale >> 16)};
        const float2 d = __half22float2(__half2(scale_bits));
        const uint2 scales[2] = {
            __ldcs(reinterpret_cast<const uint2 *>(tile + 8) + quad),
            __ldcs(reinterpret_cast<const uint2 *>(tile + 24) + quad),
        };
        const auto * codes = reinterpret_cast<const uint4 *>(tile + 40) + weight_lane;
        const uint4 first = __ldcs(codes);
        const uint4 second = __ldcs(codes + 32);
        const uint32_t packed[9] = {
            first.x, first.y, first.z, first.w,
            second.x, second.y, second.z, second.w,
            __ldcs(tile + 296 + weight_lane),
        };
        float dot[NB][4] = {};
        iq2_group<0, NB>(packed, iq2_magnitudes<0>(packed), scales, x, k, odd, dot);
        #pragma unroll
        for (int panel = 0; panel < NB; ++panel) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[panel][i] = fmaf((i < 2 ? d.x : d.y) * 0.125f, dot[panel][i], acc[panel][i]);
            }
        }
    }
    finish_tile<W, NB>(acc, out, N, os, output_tile >= 0 ? unsigned(output_tile) : row_tile);
}

} // namespace muse_38f
