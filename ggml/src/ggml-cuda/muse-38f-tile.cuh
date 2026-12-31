#pragma once
#include "muse-iq2.cuh"

namespace muse_38f {

// The wide activation tile places the two eight-token operands for the
// same IMMA lane together. One 128-bit load supplies each pair of panels.
template<int NB>
__device__ __forceinline__ void load_x(const uint32_t * x, int k, int j, uint4 & b, float4 & scale) {
    static_assert(NB == 1 || NB == 2);
    const unsigned lane = threadIdx.x & 31;
    const uint32_t * tile = x + k * (NB * 576);
    if constexpr (NB == 2) {
        b = reinterpret_cast<const uint4 *>(tile)[32*j + lane];
        scale = reinterpret_cast<const float4 *>(tile + 1024)[4*j + (lane & 3)];
    } else {
        const uint2 q = reinterpret_cast<const uint2 *>(tile)[32*j + lane];
        const float2 d = reinterpret_cast<const float2 *>(tile + 512)[4*j + (lane & 3)];
        b = make_uint4(q.x, q.y, 0, 0);
        scale = make_float4(d.x, d.y, 0, 0);
    }
}

// Give each panel a reduction warp. Keep its own partial in registers,
// sum in the original warp order, and use the common tail-masked store.
template<int W, int NB>
__device__ __forceinline__ void finish_tile(float (&acc)[NB][4], float * out, int n, int os,
                                             unsigned row_tile) {
    if constexpr (W == 1) {
        muse_iq::finish<1, NB>(acc, out, n, os, row_tile, 0);
    } else {
        static_assert(NB <= W);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        __shared__ float4 partial[NB][W - 1][32];
        #pragma unroll
        for (int p = 0; p < NB; ++p) {
            if (warp != p) {
                partial[p][warp - (warp > p)][lane] =
                    make_float4(acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < NB; ++p) {
            if (warp == p) {
                float reduced[1][4];
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    const float4 a = w == p
                        ? make_float4(acc[p][0], acc[p][1], acc[p][2], acc[p][3])
                        : partial[p][w - (w > p)][lane];
                    if (w == 0) {
                        reduced[0][0] = a.x;
                        reduced[0][1] = a.y;
                        reduced[0][2] = a.z;
                        reduced[0][3] = a.w;
                    } else {
                        reduced[0][0] += a.x;
                        reduced[0][1] += a.y;
                        reduced[0][2] += a.z;
                        reduced[0][3] += a.w;
                    }
                }
                muse_iq::finish<1, 1>(reduced, out, n, os, row_tile, p);
            }
        }
    }
}

} // namespace muse_38f
