#pragma once

#include "common.cuh"
#include "convert.cuh"
#include "muse-38kn-weight-layout.h"

#include <type_traits>

namespace muse_38f {

template<typename dst_t>
static __device__ __forceinline__ uint32_t iq1m_pair_bits(float lo, float hi) {
    if constexpr (std::is_same_v<dst_t, half>) {
        return uint32_t(__half_as_ushort(ggml_cuda_cast<half>(lo))) |
                (uint32_t(__half_as_ushort(ggml_cuda_cast<half>(hi))) << 16);
    } else {
        static_assert(std::is_same_v<dst_t, __nv_bfloat16>);
        return uint32_t(__bfloat16_as_ushort(ggml_cuda_cast<__nv_bfloat16>(lo))) |
                (uint32_t(__bfloat16_as_ushort(ggml_cuda_cast<__nv_bfloat16>(hi))) << 16);
    }
}

static __device__ __forceinline__ float4 iq1m_unpack_four(uint32_t grid, float scale, float delta) {
    return make_float4(
            scale*(int(grid & 15u) + delta),
            scale*(int((grid >> 8) & 15u) + delta),
            scale*(int((grid >> 16) & 15u) + delta),
            scale*(int((grid >> 24) & 15u) + delta));
}

template<typename dst_t>
static __global__ void iq1m_wide_kernel(
        const uint32_t * __restrict__ src, dst_t * __restrict__ dst, size_t blocks, int native_stride) {
    constexpr int words_per_block = sizeof(block_iq1_m)/sizeof(uint32_t);
    static_assert(QK_K == 256 && words_per_block == 14);
    const int lane = threadIdx.x & 31;
    const size_t block = size_t(blockIdx.x)*4 + threadIdx.x/32;
    if (block >= blocks) {
        return;
    }

    // One warp reads the complete block once. Adjacent lanes write adjacent vectors.
    const size_t storage = native_stride ? muse38kn_weight::packed_block_index<1>(
        int(block%native_stride), int(block/native_stride), native_stride) : block;
    const uint32_t word = lane < words_per_block ? src[words_per_block*storage + lane] : 0;
    const int subgroup = lane/4;
    const int fragment = lane%4;
    const uint32_t codes = __shfl_sync(0xffffffffu, word, subgroup);
    const uint32_t qh = __shfl_sync(0xffffffffu, word, 8 + subgroup/2);
    const uint32_t flags = qh >> (16*(subgroup%2) + 4*fragment);
    const uint32_t scales_lo = __shfl_sync(0xffffffffu, word, 12);
    const uint32_t scales_hi = __shfl_sync(0xffffffffu, word, 13);

    iq1m_scale_t scale;
    scale.u16 = uint16_t(((scales_lo >> 12) & 0x000fu) | ((scales_lo >> 24) & 0x00f0u) |
                         ((scales_hi >> 4) & 0x0f00u)  | ((scales_hi >> 16) & 0xf000u));
    const uint32_t scales = subgroup < 4 ? scales_lo : scales_hi;
    const int shift = 16*((subgroup/2)%2) + 6*(subgroup%2) + 3*(fragment/2);
    const float d = float(scale.f16)*(2*int((scales >> shift) & 7u) + 1);
    const float delta = flags & 8u ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    const uint32_t code = ((codes >> (8*fragment)) & 255u) | ((flags & 7u) << 8);
    const uint32_t grid = iq1s_grid_gpu[code];
    const float4 lo = iq1m_unpack_four(grid, d, delta);
    const float4 hi = iq1m_unpack_four(grid >> 4, d, delta);
    dst_t * out = dst + QK_K*block + 8*lane;

    if constexpr (std::is_same_v<dst_t, float>) {
        auto * packed = reinterpret_cast<float4 *>(out);
        packed[0] = lo;
        packed[1] = hi;
    } else {
        *reinterpret_cast<uint4 *>(out) = make_uint4(
                iq1m_pair_bits<dst_t>(lo.x, lo.y),
                iq1m_pair_bits<dst_t>(lo.z, lo.w),
                iq1m_pair_bits<dst_t>(hi.x, hi.y),
                iq1m_pair_bits<dst_t>(hi.z, hi.w));
    }
}

// Standard cuBLAS staging layout. Both buffers must be CUDA-pool aligned.
template<typename dst_t>
inline void convert_iq1m_wide(const void * src, dst_t * dst, int64_t elements, cudaStream_t stream, int native_stride = 0) {
    GGML_ASSERT(elements > 0 && elements%QK_K == 0);
    const size_t blocks = size_t(elements)/QK_K;
    const size_t grid = (blocks + 3)/4;
    GGML_ASSERT(grid <= 0x7fffffffu);
    iq1m_wide_kernel<<<unsigned(grid), 128, 0, stream>>>(static_cast<const uint32_t *>(src), dst, blocks, native_stride);
}

}
