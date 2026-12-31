#pragma once

#include "muse-38f-tile.cuh"
#include "muse-38kn-iq3-pack.h"

namespace muse38kn::iq3 {

static __device__ const signed_lut grids = build_lut();

// Each warp transfers one compressed 16-row block in four coalesced steps.
// Cache weights in L2 so this stream leaves activation data and grids in L1.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define MUSE38KN_IQ3_CP_ASYNC
static __device__ __forceinline__ void stage(uint32_t * dst, const uint32_t * src, int lane) {
    const auto base = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    constexpr int pieces = tile_bytes / 16;
    #pragma unroll
    for (int i = 0; i < (pieces + 31) / 32; ++i) {
        const int part = 32 * i + lane;
        if (part < pieces) {
            const unsigned shared = base + 16 * part;
            const uint32_t * global = src + 4 * part;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared), "l"(global) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

static __device__ __forceinline__ uint2 decode_pair(uint32_t encoded) {
    const uint32_t low = encoded & 255u;
    const uint32_t high = (encoded >> 8) & 255u;
    uint32_t signs = encoded >> 16;
    signs |= (__popc(signs) & 1u) << 7;
    return make_uint2(__ldg(&grids.values[signs & 15u][low]),
                      __ldg(&grids.values[signs >> 4][high]));
}

template<int Group, int Panels, bool Single = false>
static __device__ __forceinline__ void accumulate_group(
        const uint32_t * tile, const uint32_t * activation, int k, int lane,
        uint32_t low_scales, uint32_t high_scales, float (&dot)[Panels][4]) {
    uint4 b;
    float4 scale;
    if constexpr (Single) {
        const uint32_t * x = activation + k * 576;
        const uint2 q = reinterpret_cast<const uint2 *>(x)[32 * Group + (lane & 3)];
        const float2 d = reinterpret_cast<const float2 *>(x + 512)[4 * Group];
        b = make_uint4(q.x, q.y, 0, 0);
        scale = make_float4(d.x, d.y, 0, 0);
    } else {
        muse_38f::load_x<Panels>(activation, k, Group, b, scale);
    }
    const uint2 w0 = decode_pair(code<2 * Group>(tile, lane));
    const uint2 w1 = decode_pair(code<2 * Group + 1>(tile, lane));
    const int s0 = 1 + 2 * int((low_scales >> (4 * Group)) & 15u);
    const int s1 = 1 + 2 * int((high_scales >> (4 * Group)) & 15u);
    #pragma unroll
    for (int p = 0; p < Panels; ++p) {
        const int4 value = muse_iq::imul(w0.x, w1.x, w0.y, w1.y,
                                        p == 0 ? b.x : b.z, p == 0 ? b.y : b.w);
        const float dx = p == 0 ? scale.x : scale.z;
        dot[p][0] = fmaf(dx, float(value.x * s0), dot[p][0]);
        dot[p][2] = fmaf(dx, float(value.z * s1), dot[p][2]);
        if constexpr (!Single) {
            const float dy = p == 0 ? scale.y : scale.w;
            dot[p][1] = fmaf(dy, float(value.y * s0), dot[p][1]);
            dot[p][3] = fmaf(dy, float(value.w * s1), dot[p][3]);
        }
    }
}

template<int Warps, int Panels, bool Single = false>
static __device__ __forceinline__ void project_tile(
        const uint32_t * __restrict__ weights, const uint32_t * __restrict__ activation,
        float * __restrict__ out, int K, int n, int stride, unsigned row_tile,
        int output_tile = -1) {
#if defined(MUSE38KN_IQ3_CP_ASYNC)
    static_assert(Warps == 2 || Warps == 4);
    static_assert(Panels == 1 || Panels == 2);
    static_assert(!Single || Panels == 1);
    __shared__ __align__(16) uint32_t ring[Warps][2][tile_words];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_group = lane / 4;
    const int blocks = K / reduction_rows;
    const uint32_t * base = weights + size_t(row_tile) * blocks * tile_words;
    float acc[Panels][4] = {};

    if (warp < blocks) {
        stage(ring[warp][0], base + warp * tile_words, lane);
    }
    int slot = 0;
    for (int k = warp; k < blocks; k += Warps) {
        const int next = k + Warps;
        if (next < blocks) {
            stage(ring[warp][1 - slot], base + next * tile_words, lane);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncwarp();

        const uint32_t * tile = ring[warp][slot];
        const uint32_t scale_bits = tile[row_group];
        const __half2_raw raw = {uint16_t(scale_bits), uint16_t(scale_bits >> 16)};
        const float2 scale = __half22float2(__half2(raw));
        const uint32_t low_scales = tile[8 + row_group];
        const uint32_t high_scales = tile[16 + row_group];
        float dot[Panels][4] = {};
        accumulate_group<0, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);
        accumulate_group<1, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);
        accumulate_group<2, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);
        accumulate_group<3, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);
        accumulate_group<4, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);
        accumulate_group<5, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);
        accumulate_group<6, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);
        accumulate_group<7, Panels, Single>(tile, activation, k, lane, low_scales, high_scales, dot);

        const float s0 = scale.x * 0.25f;
        const float s1 = scale.y * 0.25f;
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            acc[p][0] = fmaf(s0, dot[p][0], acc[p][0]);
            acc[p][2] = fmaf(s1, dot[p][2], acc[p][2]);
            if constexpr (!Single) {
                acc[p][1] = fmaf(s0, dot[p][1], acc[p][1]);
                acc[p][3] = fmaf(s1, dot[p][3], acc[p][3]);
            }
        }
        __syncwarp();
        slot = 1 - slot;
    }
    if constexpr (Single) {
        muse_iq::one_finish<Warps>(acc, out);
    } else {
        muse_38f::finish_tile<Warps, Panels>(acc, out, n, stride, output_tile >= 0 ? unsigned(output_tile) : row_tile);
    }
#else
    (void) weights;
    (void) activation;
    (void) out;
    (void) K;
    (void) n;
    (void) stride;
    (void) row_tile;
    (void) output_tile;
#if defined(__CUDA_ARCH__)
    asm volatile("trap;");
#endif
#endif
}

template<int Warps, int Panels, bool Single = false>
static __global__ void __launch_bounds__(32 * Warps, Warps == 2 ? 8 : 4) project(
        const uint32_t * weights, const uint32_t * activation, float * out, int K, int n, int stride) {
    project_tile<Warps, Panels, Single>(weights, activation, out, K, n, stride, blockIdx.x);
}

template<int Panels>
inline void launch(const uint32_t * w, const uint32_t * x, float * y,
        int K, int M, int n, int stride, cudaStream_t stream) {
    if (M == 19968) {
        project<2, Panels><<<M / 16, 64, 0, stream>>>(w, x, y, K, n, stride);
    } else {
        project<4, Panels><<<M / 16, 128, 0, stream>>>(w, x, y, K, n, stride);
    }
}

#undef MUSE38KN_IQ3_CP_ASYNC

} // namespace muse38kn::iq3
