#pragma once
#include "muse-38f-q4.cuh"

namespace muse_38f {

template<int Group>
__device__ __forceinline__ void q4_prefill_group(
        const uint4 * __restrict__ fragments, const uint32_t (&scale)[2][3],
        const float2 (&base)[2], const uint32_t * __restrict__ activation,
        int panel_pair, float (&acc)[4][4]) {
    const int lane = threadIdx.x & 31;
    const uint4 weights = fragments[32 * Group + lane];
    const uint32_t * group = activation + 576 * Group;
    const uint32_t s0 = q4_scale<Group>(scale[0]);
    const uint32_t s1 = q4_scale<Group>(scale[1]);
    const float2 mul[2] = {
        make_float2(base[0].x * float(s0 & 63), base[0].y * float((s0 >> 6) & 63)),
        make_float2(base[1].x * float(s1 & 63), base[1].y * float((s1 >> 6) & 63)),
    };

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int pair = panel_pair + p;
        const uint4 values = reinterpret_cast<const uint4 *>(group)[32 * pair + lane];
        const uint4 metadata = reinterpret_cast<const uint4 *>(group + 512)[4 * pair + (lane & 3)];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int4 result = muse_iq::imul(weights.x, weights.y, weights.z, weights.w,
                    t ? values.z : values.x, t ? values.w : values.y);
            const float2 d[2] = {
                q4_half2(t ? metadata.z : metadata.x),
                q4_half2(t ? metadata.w : metadata.y),
            };
            const int dots[4] = {result.x, result.y, result.z, result.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float & dst = acc[2 * p + t][i];
                dst = fmaf(d[i & 1].x * mul[i >> 1].x, float(dots[i]),
                           fmaf(-d[i & 1].y, mul[i >> 1].y, dst));
            }
        }
    }
}

template<int W>
__global__ void __launch_bounds__(32 * W, W == 2 ? 8 : 5) q4_prefill_projection(
        const uint32_t * __restrict__ w, const uint32_t * __restrict__ x,
        float * __restrict__ y, int K, int os) {
    static_assert(W == 2 || W == 4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    const int blocks = K / 256;
    const int tile = int(blockIdx.y)*(W/2) + (warp >> 1);
    const int panel_pair = 2 * (warp & 1);
    __shared__ uint4 fragments[8 * 32];
    float acc[4][4] = {};

    for (int k = 0; k < blocks; ++k) {
        const uint32_t * packed = w + 576 * (blockIdx.x * blocks + k);
        const uint4 * nibble = reinterpret_cast<const uint4 *>(packed + 64) + lane;
        // A packed vector holds two K groups. Share both IMMA fragments
        // across every 32-token warp, including the second 64-token tile.
        #pragma unroll
        for (int part = 0; part < 4 / W; ++part) {
            constexpr uint32_t mask = 0x0f0f0f0fu;
            const int pair = W * part + warp;
            const uint4 q = nibble[32 * pair];
            fragments[64 * pair + lane] =
                make_uint4(q.x & mask, q.y & mask, q.z & mask, q.w & mask);
            fragments[64 * pair + 32 + lane] =
                make_uint4((q.x >> 4) & mask, (q.y >> 4) & mask, (q.z >> 4) & mask, (q.w >> 4) & mask);
        }
        const float2 d[2] = {q4_half2(packed[quad]), q4_half2(packed[8 + quad])};
        uint32_t scale[2][3];
        #pragma unroll
        for (int row_half = 0; row_half < 2; ++row_half) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                scale[row_half][i] = packed[16 + 16 * i + 8 * row_half + quad];
            }
        }
        __syncthreads();
        const uint32_t * activation = x + (tile * blocks + k) * 8 * 576;
        q4_prefill_group<0>(fragments, scale, d, activation, panel_pair, acc);
        q4_prefill_group<1>(fragments, scale, d, activation, panel_pair, acc);
        q4_prefill_group<2>(fragments, scale, d, activation, panel_pair, acc);
        q4_prefill_group<3>(fragments, scale, d, activation, panel_pair, acc);
        q4_prefill_group<4>(fragments, scale, d, activation, panel_pair, acc);
        q4_prefill_group<5>(fragments, scale, d, activation, panel_pair, acc);
        q4_prefill_group<6>(fragments, scale, d, activation, panel_pair, acc);
        q4_prefill_group<7>(fragments, scale, d, activation, panel_pair, acc);
        __syncthreads();
    }

    const int row_base = 16 * blockIdx.x + quad;
    const int token_base = int(blockIdx.y)*(32*W) + 32*warp + 2*(lane & 3);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = token_base + 8 * p + (i & 1);
            y[token * os + row_base + 8 * (i >> 1)] = acc[p][i];
        }
    }
}

inline void prefill_q4(const uint32_t * w, const uint32_t * x, float * y, int K,
        int M, int N, int os, cudaStream_t stream) {
    if (N == 64) {
        q4_prefill_projection<2><<<M / 16, 64, 0, stream>>>(w, x, y, K, os);
    } else if (N == 128 || N == 256 || N == 512) {
        // Each CTA keeps the existing 128-row reduction over its own panel.
        q4_prefill_projection<4><<<dim3(M/16, N/128), 128, 0, stream>>>(w, x, y, K, os);
    }
}

} // namespace muse_38f
