#pragma once
#include "muse-38f-tile.cuh"

namespace muse_38f {

template<int Bits, int WordCount>
__device__ __forceinline__ uint32_t iq3_extract(const uint32_t (&words)[WordCount], int index) {
    const int bit = Bits * index;
    const int word = bit / 32;
    const int shift = bit % 32;
    return shift > 32 - Bits ? __funnelshift_r(words[word], words[word + 1], shift)
                             : words[word] >> shift;
}

template<bool IsXXS, int WordCount>
__device__ __forceinline__ uint4 iq3_decode(const uint32_t (&words)[WordCount], int group) {
    if constexpr (IsXXS) {
        const uint32_t first = iq3_extract<23>(words, 2 * group);
        const uint32_t second = iq3_extract<23>(words, 2 * group + 1);
        uint32_t first_signs = (first >> 16) & 127u;
        uint32_t second_signs = (second >> 16) & 127u;
        first_signs |= (__popc(first_signs) & 1u) << 7;
        second_signs |= (__popc(second_signs) & 1u) << 7;
        return make_uint4(
            muse_iq::apply_sign(__ldg(muse_iq::tablexx + (first & 255u)), first_signs),
            muse_iq::apply_sign(__ldg(muse_iq::tablexx + (second & 255u)), second_signs),
            muse_iq::apply_sign(__ldg(muse_iq::tablexx + ((first >> 8) & 255u)), first_signs >> 4),
            muse_iq::apply_sign(__ldg(muse_iq::tablexx + ((second >> 8) & 255u)), second_signs >> 4));
    } else {
        uint32_t codes[4];
        uint32_t magnitudes[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            codes[i] = iq3_extract<13>(words, 4 * group + i);
            magnitudes[i] = __ldg(muse_iq::table3 + (codes[i] & 511u));
        }
        return make_uint4(muse_iq::apply_sign(magnitudes[0], codes[0] >> 9),
                          muse_iq::apply_sign(magnitudes[1], codes[1] >> 9),
                          muse_iq::apply_sign(magnitudes[2], codes[2] >> 9),
                          muse_iq::apply_sign(magnitudes[3], codes[3] >> 9));
    }
}

template<int Kind, int W, int NB>
__device__ __forceinline__ void iq3_tile(const uint32_t * __restrict__ src,
                                       const uint32_t * __restrict__ x,
                                       float * __restrict__ out, int K, int N, int os, unsigned row_tile, int output_tile = -1) {
    static_assert(Kind == 3 || Kind == 7);
    static_assert((W == 2 || W == 4) && (NB == 1 || NB == 2));
    constexpr bool is_xxs = Kind == 7;
    constexpr int words_per_tile = is_xxs ? 392 : 440;
    constexpr int vector_loads = is_xxs ? 2 : 3;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row_group = lane / 4;
    const int k_tiles = K / 256;
    float acc[NB][4] = {};

    for (int k = warp; k < k_tiles; k += W) {
        const uint32_t * tile = src + size_t(words_per_tile) * (size_t(row_tile) * k_tiles + k);
        const uint32_t scale_bits = __ldcs(tile + row_group);
        const float2 scale = __half22float2(*reinterpret_cast<const half2 *>(&scale_bits));
        const uint32_t low_scales = __ldcs(tile + 8 + row_group);
        const uint32_t high_scales = __ldcs(tile + 16 + row_group);

        uint32_t words[is_xxs ? 12 : 13];
        #pragma unroll
        for (int i = 0; i < vector_loads; ++i) {
            const uint4 packet = __ldcs(reinterpret_cast<const uint4 *>(tile + 24) + 32 * i + lane);
            words[4 * i] = packet.x;
            words[4 * i + 1] = packet.y;
            words[4 * i + 2] = packet.z;
            words[4 * i + 3] = packet.w;
        }
        if constexpr (is_xxs) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                words[8 + i] = __ldcs(tile + 280 + 32 * i + lane);
            }
            words[11] = __ldcs(reinterpret_cast<const uint16_t *>(tile + 376) + lane);
        } else {
            words[12] = __ldcs(tile + 408 + lane);
        }

        float dot[NB][4] = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            // Read the activation panels alongside the independent codebook lookups.
            uint4 b;
            float4 ds;
            load_x<NB>(x, k, j, b, ds);
            const uint4 a = iq3_decode<is_xxs>(words, j);
            const int lo = 1 + 2 * int((low_scales >> (4 * j)) & 15u);
            const int hi = 1 + 2 * int((high_scales >> (4 * j)) & 15u);
            #pragma unroll
            for (int panel = 0; panel < NB; ++panel) {
                const int4 value = muse_iq::imul(a.x, a.y, a.z, a.w,
                                                panel ? b.z : b.x, panel ? b.w : b.y);
                const float dx = panel ? ds.z : ds.x;
                const float dy = panel ? ds.w : ds.y;
                dot[panel][0] = fmaf(dx, muse_iq::iq3_verification_scale<!is_xxs>(value.x, lo), dot[panel][0]);
                dot[panel][1] = fmaf(dy, muse_iq::iq3_verification_scale<!is_xxs>(value.y, lo), dot[panel][1]);
                dot[panel][2] = fmaf(dx, muse_iq::iq3_verification_scale<!is_xxs>(value.z, hi), dot[panel][2]);
                dot[panel][3] = fmaf(dy, muse_iq::iq3_verification_scale<!is_xxs>(value.w, hi), dot[panel][3]);
            }
        }

        const float lo = scale.x * (is_xxs ? 0.25f : 1.0f);
        const float hi = scale.y * (is_xxs ? 0.25f : 1.0f);
        #pragma unroll
        for (int panel = 0; panel < NB; ++panel) {
            acc[panel][0] = fmaf(lo, dot[panel][0], acc[panel][0]);
            acc[panel][1] = fmaf(lo, dot[panel][1], acc[panel][1]);
            acc[panel][2] = fmaf(hi, dot[panel][2], acc[panel][2]);
            acc[panel][3] = fmaf(hi, dot[panel][3], acc[panel][3]);
        }
    }
    finish_tile<W, NB>(acc, out, N, os, output_tile >= 0 ? unsigned(output_tile) : row_tile);
}

} // namespace muse_38f
