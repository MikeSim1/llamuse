#pragma once
#include "muse-38f-tile.cuh"

namespace muse_38f {

__device__ __forceinline__ float2 q4_half2(uint32_t bits) {
    const __half2_raw raw = {uint16_t(bits), uint16_t(bits >> 16)};
    return __half22float2(__half2(raw));
}

template<bool Sigmoid>
__global__ void pack_q4_wide(const float * __restrict__ x, const float * __restrict__ up,
        uint32_t * __restrict__ out, int n, int stride) {
    const int thread = threadIdx.x;
    const int token = blockIdx.x;
    const int row = token < n ? token : 0;
    const int channel = blockIdx.y * 256 + thread * 4;
    const int subgroup = thread >> 3;
    const int lane = thread & 7;
    const auto source = reinterpret_cast<const float4 *>(x + row * stride + channel)[0];
    float values[4] = {source.x, source.y, source.z, source.w};
    if constexpr (Sigmoid) {
        const auto attention = reinterpret_cast<const float4 *>(up + row * stride + channel)[0];
        const float adjacent[4] = {attention.x, attention.y, attention.z, attention.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float factor = 1.0f / (1.0f + expf(-values[i]));
            values[i] = factor * adjacent[i];
        }
    }
    float maximum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) maximum = fmaxf(maximum, fabsf(values[i]));
    #pragma unroll
    for (int bit = 4; bit; bit >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, bit));
    }
    const float inv = maximum > 0.0f ? 127.0f / maximum : 0.0f;
    uint32_t packed = 0;
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = int(roundf(values[i] * inv));
        packed |= (uint32_t(q) & 255) << (8 * i);
        sum += q;
    }
    #pragma unroll
    for (int bit = 4; bit; bit >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, bit);

    const int panel = token >> 3;
    const int column = token & 7;
    const int word = 64 * subgroup + 8 * column + 2 * (lane & 3) + (lane >> 2);
    auto * tile = out + 1152 * blockIdx.y;
    tile[muse_iq::activation_word<true>(word, panel)] = packed;
    if (lane == 0) {
        const float scale = maximum > 0.0f ? 1.0f / inv : 0.0f;
        const __half2_raw ds = __floats2half2_rn(scale, scale * sum);
        const int affine_metadata = 512 + 8 * subgroup + column;
        tile[muse_iq::activation_word<true>(affine_metadata, panel)] =
            (uint32_t(ds.y) << 16) | uint32_t(ds.x);
    }
}

inline void pack_q4(const float * x, const float * up, uint32_t * dst,
        int K, int n, int stride, bool sigmoid, cudaStream_t stream) {
    if (n > 8) {
        const dim3 grid(16, K / 256);
        // Scalar input packing on the existing path only needs FP32 alignment.
        // The wide pack loads float4, so callers must check row alignment.
        if (sigmoid) {
            pack_q4_wide<true><<<grid, 64, 0, stream>>>(x, up, dst, n, stride);
        } else {
            pack_q4_wide<false><<<grid, 64, 0, stream>>>(x, nullptr, dst, n, stride);
        }
    } else {
        const dim3 grid(8, K / 256);
        if (sigmoid) {
            muse_iq::act<float, true, false, true, true><<<grid, 64, 0, stream>>>(x, dst, K, n, stride, up);
        } else {
            muse_iq::act<float, true><<<grid, 64, 0, stream>>>(x, dst, K, n, stride);
        }
    }
}

template<int Group>
__device__ __forceinline__ uint32_t q4_scale(const uint32_t (&words)[3]) {
    constexpr int word = 12 * Group / 32;
    constexpr int shift = 12 * Group % 32;
    if constexpr (shift > 20) {
        return __funnelshift_r(words[word], words[word + 1], shift);
    } else {
        return words[word] >> shift;
    }
}

template<int Group, int NB>
__device__ __forceinline__ void q4_group(uint4 codes, const uint32_t (&scale)[2][3],
        const uint32_t * x, float (&dot)[NB][4], float (&minimum)[NB][4]) {
    constexpr uint32_t nibble_mask = 0x0f0f0f0fu;
    constexpr int shift = 4 * (Group & 1);
    const uint32_t a0 = (codes.x >> shift) & nibble_mask;
    const uint32_t a1 = (codes.y >> shift) & nibble_mask;
    const uint32_t a2 = (codes.z >> shift) & nibble_mask;
    const uint32_t a3 = (codes.w >> shift) & nibble_mask;
    const uint32_t scale0 = q4_scale<Group>(scale[0]);
    const uint32_t scale1 = q4_scale<Group>(scale[1]);
    const int ds[2] = {int(scale0 & 63), int(scale1 & 63)};
    const float ms[2] = {float((scale0 >> 6) & 63), float((scale1 >> 6) & 63)};

    uint4 operand;
    uint4 affine;
    const int lane = threadIdx.x & 31;
    const int pair = 4 * Group + (lane & 3);
    if constexpr (NB == 2) {
        operand = reinterpret_cast<const uint4 *>(x)[32 * Group + lane];
        affine = reinterpret_cast<const uint4 *>(x + 1024)[pair];
    } else {
        const uint2 ab = reinterpret_cast<const uint2 *>(x)[32 * Group + lane];
        const uint2 am = reinterpret_cast<const uint2 *>(x + 512)[pair];
        operand = make_uint4(ab.x, ab.y, 0, 0);
        affine = make_uint4(am.x, am.y, 0, 0);
    }
    #pragma unroll
    for (int panel = 0; panel < NB; ++panel) {
        const float2 ax[2] = {q4_half2(panel ? affine.z : affine.x), q4_half2(panel ? affine.w : affine.y)};
        const int4 c = muse_iq::imul(a0, a1, a2, a3, panel ? operand.z : operand.x, panel ? operand.w : operand.y);
        const int products[4] = {c.x, c.y, c.z, c.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot[panel][i] = fmaf(ax[i & 1].x, float(products[i] * ds[i >> 1]), dot[panel][i]);
            minimum[panel][i] = fmaf(ax[i & 1].y, ms[i >> 1], minimum[panel][i]);
        }
    }
}

template<int Pair, int NB>
__device__ __forceinline__ void q4_pair(const uint4 * weights, const uint32_t (&scale)[2][3],
        const uint32_t * x, float (&dot)[NB][4], float (&minimum)[NB][4]) {
    // Each vector contains the low and high nibbles for consecutive groups.
    const uint4 codes = __ldcs(weights + 32 * Pair);
    q4_group<2 * Pair, NB>(codes, scale, x, dot, minimum);
    q4_group<2 * Pair + 1, NB>(codes, scale, x, dot, minimum);
}

template<int NB>
__global__ void __launch_bounds__(128, NB == 1 ? 6 : 5) q4_projection(const uint32_t * __restrict__ w,
        const uint32_t * __restrict__ x, float * __restrict__ y, int K, int n, int os) {
    constexpr int warps = 4;
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    const int groups = K / 256;
    float acc[NB][4] = {};

    for (int k = threadIdx.x >> 5; k < groups; k += warps) {
        const uint32_t * tile = w + 576 * (blockIdx.x * groups + k);
        const float2 d[2] = {q4_half2(tile[quad]), q4_half2(tile[8 + quad])};
        uint32_t scale[2][3];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) scale[i][j] = tile[16 + 16 * j + 8 * i + quad];
        }
        float dot[NB][4] = {};
        float minimum[NB][4] = {};
        const uint4 * weights = reinterpret_cast<const uint4 *>(tile + 64) + lane;
        const uint32_t * activations = x + NB * 576 * k;
        q4_pair<0, NB>(weights, scale, activations, dot, minimum);
        q4_pair<1, NB>(weights, scale, activations, dot, minimum);
        q4_pair<2, NB>(weights, scale, activations, dot, minimum);
        q4_pair<3, NB>(weights, scale, activations, dot, minimum);
        #pragma unroll
        for (int panel = 0; panel < NB; ++panel) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto s = d[i >> 1];
                acc[panel][i] = fmaf(s.x, dot[panel][i], fmaf(-s.y, minimum[panel][i], acc[panel][i]));
            }
        }
    }
    finish_tile<warps, NB>(acc, y, n, os, blockIdx.x);
}

inline void project_q4(const uint32_t * w, const uint32_t * x, float * y,
        int K, int M, int n, int os, cudaStream_t stream) {
    if (n <= 8) {
        q4_projection<1><<<M / 16, 128, 0, stream>>>(w, x, y, K, n, os);
    } else {
        q4_projection<2><<<M / 16, 128, 0, stream>>>(w, x, y, K, n, os);
    }
}

} // namespace muse_38f
