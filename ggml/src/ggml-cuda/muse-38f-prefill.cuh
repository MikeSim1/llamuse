#pragma once

#include "muse-iq2.cuh"
#include "../muse-38kn-prefill.h"

namespace muse_38f {

constexpr int prefill_threads = 64;

template<bool XX, int Word>
__device__ __forceinline__ uint32_t prefill_weight_word(const uint32_t * packed, int lane) {
    if constexpr (Word < (XX ? 8 : 12)) {
        return packed[24 + 128*(Word/4) + lane*4 + Word%4];
    } else if constexpr (XX && Word == 11) {
        return reinterpret_cast<const uint16_t *>(packed + 376)[lane];
    } else {
        return packed[(XX ? 280 + 32*(Word - 8) : 408) + lane];
    }
}

template<bool XX, int Bit>
__device__ __forceinline__ uint32_t prefill_weight_code(const uint32_t * packed, int lane) {
    constexpr int width = XX ? 23 : 13;
    constexpr int shift = Bit%32;
    uint32_t code = prefill_weight_word<XX, Bit/32>(packed, lane) >> shift;
    if constexpr (shift + width > 32) {
        code |= prefill_weight_word<XX, Bit/32 + 1>(packed, lane) << (32 - shift);
    }
    return code;
}

template<bool XX, int Group, int Fragment, bool Rotate>
__device__ __forceinline__ void prefill_decode(const uint32_t * packed, int lane, uint32_t (&shared)[8][4][32]) {
    const auto code_word = [](uint32_t word) {
        if constexpr (Rotate) {
            return muse38kn::prefill::rotate_iq3_word(word);
        }
        return word;
    };
    if constexpr (XX) {
        const uint32_t code = prefill_weight_code<true, 23*(2*Group + Fragment)>(packed, lane);
        uint32_t signs = (code >> 16) & 127;
        signs |= uint32_t(__popc(signs) & 1) << 7;
        shared[Group][Fragment][lane] = code_word(muse_iq::apply_sign(__ldg(muse_iq::tablexx + (code & 255)) >> 1, signs));
        shared[Group][Fragment + 2][lane] = code_word(muse_iq::apply_sign(__ldg(muse_iq::tablexx + ((code >> 8) & 255)) >> 1, signs >> 4));
    } else {
        const uint32_t code = prefill_weight_code<false, 13*(4*Group + Fragment)>(packed, lane);
        shared[Group][Fragment][lane] = code_word(muse_iq::apply_sign(__ldg(muse_iq::table3 + (code & 511)), code >> 9));
    }
}

template<bool XX, int Group, bool Rotate = false>
__device__ __forceinline__ void prefill_decode_group(const uint32_t * packed, int lane, uint32_t (&shared)[8][4][32]) {
    prefill_decode<XX, Group, 0, Rotate>(packed, lane, shared);
    prefill_decode<XX, Group, 1, Rotate>(packed, lane, shared);
    if constexpr (!XX) {
        prefill_decode<false, Group, 2, Rotate>(packed, lane, shared);
        prefill_decode<false, Group, 3, Rotate>(packed, lane, shared);
    }
}

template<bool XX, int First>
__device__ __forceinline__ void prefill_decode_half(const uint32_t * packed, int lane, uint32_t (&shared)[8][4][32]) {
    prefill_decode_group<XX, First + 0>(packed, lane, shared);
    prefill_decode_group<XX, First + 1>(packed, lane, shared);
    prefill_decode_group<XX, First + 2>(packed, lane, shared);
    prefill_decode_group<XX, First + 3>(packed, lane, shared);
}

template<bool XX, bool Rotate, int Group>
__device__ __forceinline__ void prefill_decode_pair(const uint32_t * packed, int lane, uint32_t (&shared)[8][4][32]) {
    prefill_decode_group<XX, Group, Rotate>(packed, lane, shared);
    prefill_decode_group<XX, Group + 1, Rotate>(packed, lane, shared);
}

template<bool Rotate>
__device__ __forceinline__ float prefill_scaled_iq3(int dot, int scale) {
    if constexpr (Rotate) {
        // The four-point transform may exceed the fast integer-bias conversion range.
        return float(dot * scale);
    }
    return muse_iq::muse_scaled_dot(dot, scale);
}

// Each warp owns 32 output tokens. Its K reduction matches the parent 64-token tile.
template<bool XX, int Warps = 2, bool Rotate = false>
__device__ __forceinline__ void prefill_iq3_tile(
        const uint32_t * __restrict__ w, const uint32_t * __restrict__ x,
        float * __restrict__ y, int K, int N, int os, int row_tile, int token_tile,
        uint32_t (&decoded)[8][4][32]) {
    static_assert((Warps == 2 && !Rotate) || Warps == 4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int blocks = K/256;
    const int row_base = row_tile*16;
    const int token_base = token_tile*(Warps*32) + warp*32;
    const int act_tile = Warps == 4 ? muse38kn::prefill::panel_tile(token_tile, warp) : token_tile;
    float accum[4][4] = {};

    for (int k = 0; k < blocks; ++k) {
        const uint32_t * packed = w + (XX ? 392 : 440)*(row_tile*blocks + k);
        if constexpr (Warps == 4) {
            switch (warp) {
                case 0: prefill_decode_pair<XX, Rotate, 0>(packed, lane, decoded); break;
                case 1: prefill_decode_pair<XX, Rotate, 2>(packed, lane, decoded); break;
                case 2: prefill_decode_pair<XX, Rotate, 4>(packed, lane, decoded); break;
                case 3: prefill_decode_pair<XX, Rotate, 6>(packed, lane, decoded); break;
            }
        } else {
            if (warp == 0) {
                prefill_decode_half<XX, 0>(packed, lane, decoded);
            } else {
                prefill_decode_half<XX, 4>(packed, lane, decoded);
            }
        }
        const uint32_t packed_scale = packed[group];
        const __half2_raw half_scale = {uint16_t(packed_scale), uint16_t(packed_scale >> 16)};
        const float2 weight_scale = __half22float2(__half2(half_scale));
        const uint32_t scales[2] = {packed[8 + group], packed[16 + group]};
        __syncthreads();

        float dot[4][4] = {};
        const uint32_t * activation = x + (act_tile*blocks + k)*8*576;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto & a = decoded[j];
            const auto * panel = activation + j*576;
            const int s0 = 1 + int((scales[0] >> (4*j)) & 15)*2;
            const int s1 = 1 + int((scales[1] >> (4*j)) & 15)*2;
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int panel_pair = muse38kn::prefill::panel_pair(warp, pair);
                const uint4 b = reinterpret_cast<const uint4 *>(panel)[32*panel_pair + lane];
                const float4 scale = reinterpret_cast<const float4 *>(panel + 512)[4*panel_pair + thread];
                const int4 c0 = muse_iq::imul(a[0][lane], a[1][lane], a[2][lane], a[3][lane], b.x, b.y);
                const int4 c1 = muse_iq::imul(a[0][lane], a[1][lane], a[2][lane], a[3][lane], b.z, b.w);
                dot[2*pair][0] = fmaf(scale.x, prefill_scaled_iq3<Rotate>(c0.x, s0), dot[2*pair][0]);
                dot[2*pair][1] = fmaf(scale.y, prefill_scaled_iq3<Rotate>(c0.y, s0), dot[2*pair][1]);
                dot[2*pair][2] = fmaf(scale.x, prefill_scaled_iq3<Rotate>(c0.z, s1), dot[2*pair][2]);
                dot[2*pair][3] = fmaf(scale.y, prefill_scaled_iq3<Rotate>(c0.w, s1), dot[2*pair][3]);
                dot[2*pair + 1][0] = fmaf(scale.z, prefill_scaled_iq3<Rotate>(c1.x, s0), dot[2*pair + 1][0]);
                dot[2*pair + 1][1] = fmaf(scale.w, prefill_scaled_iq3<Rotate>(c1.y, s0), dot[2*pair + 1][1]);
                dot[2*pair + 1][2] = fmaf(scale.z, prefill_scaled_iq3<Rotate>(c1.z, s1), dot[2*pair + 1][2]);
                dot[2*pair + 1][3] = fmaf(scale.w, prefill_scaled_iq3<Rotate>(c1.w, s1), dot[2*pair + 1][3]);
            }
        }
        #pragma unroll
        for (int token = 0; token < 4; ++token) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                // H4 weights and H4/2 activations produce twice the original dot.
                constexpr float factor = (XX ? 0.5f : 1.0f) * (Rotate ? 0.5f : 1.0f);
                accum[token][i] = fmaf((i < 2 ? weight_scale.x : weight_scale.y)*factor,
                        dot[token][i], accum[token][i]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int panel = 0; panel < 4; ++panel) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = token_base + 8*panel + 2*thread + (i & 1);
            if (token < N) {
                y[token*os + row_base + group + 8*(i/2)] = accum[panel][i];
            }
        }
    }
}

template<bool XX>
__global__ void __launch_bounds__(prefill_threads, 8) prefill(
        const uint32_t * __restrict__ w, const uint32_t * __restrict__ x,
        float * __restrict__ y, int K, int N, int os) {
    __shared__ uint32_t decoded[8][4][32];
    prefill_iq3_tile<XX>(w, x, y, K, N, os, blockIdx.y, blockIdx.x, decoded);
}

template<bool XX, bool Rotate>
__global__ void __launch_bounds__(muse38kn::prefill::threads_128_tile, 5) prefill_iq3_wide(
        const uint32_t * __restrict__ w, const uint32_t * __restrict__ x,
        float * __restrict__ y, int K, int N, int os) {
    __shared__ uint32_t decoded[8][4][32];
    prefill_iq3_tile<XX, 4, Rotate>(w, x, y, K, N, os, blockIdx.y, blockIdx.x, decoded);
}

}
