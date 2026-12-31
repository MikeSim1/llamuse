#pragma once
#include "vecdotq.cuh"
#include "muse-38kn-weight-layout.h"

namespace muse_38f {

struct iq1m_fragment {
    int values[8];
    float block_scale;
    int low_scale;
    int high_scale;
};

static __device__ __forceinline__ iq1m_fragment decode_iq1m(const block_iq1_m & weight, int group) {
    iq1m_fragment fragment;
    const uint32_t codes = static_cast<uint32_t>(get_int_b4(weight.qs, group));
    const uint32_t high = reinterpret_cast<const uint16_t *>(weight.qh)[group];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t code = (codes >> (8 * i)) & 0xffu;
        const uint32_t flags = (high >> (4 * i)) & 0xfu;
        const uint32_t grid = iq1s_grid_gpu[code | ((flags & 7u) << 8)];
        // Each nibble is 0..2. Convert 8*q-7 or 8*q-9 to signed bytes without a carry between bytes.
        const uint32_t bias = (flags & 8u) ? 0x77777777u : 0x79797979u;
        fragment.values[2 * i]     = (((grid & 0x0f0f0f0fu) << 3) + bias) ^ 0x80808080u;
        fragment.values[2 * i + 1] = (((grid >> 1) & 0x78787878u) + bias) ^ 0x80808080u;
    }

    const uint16_t * scales = reinterpret_cast<const uint16_t *>(weight.scales);
    iq1m_scale_t bits;
    bits.u16 = (scales[0] >> 12) | ((scales[1] >> 8) & 0x00f0) |
               ((scales[2] >> 4) & 0x0f00) | (scales[3] & 0xf000);
    fragment.block_scale = __half2float(bits.f16);
    const int subgroup_scales = scales[group / 2] >> (6 * (group % 2));
    fragment.low_scale = 2 * (subgroup_scales & 7) + 1;
    fragment.high_scale = 2 * ((subgroup_scales >> 3) & 7) + 1;
    return fragment;
}

template<int N>
static __device__ __forceinline__ void iq1m_small_tile(
        const block_iq1_m * __restrict__ weights, const block_q8_1 * __restrict__ activations,
        float * __restrict__ dst, int weight_row_stride, int q8_token_stride, int dst_token_stride, int row) {
    static_assert(N >= 2 && N <= 8);
    constexpr int warps = N <= 4 ? 4 : 2;
    constexpr int warp_size = 32;
    constexpr int groups = QI1_M;
    constexpr int blocks_per_row = 6656 / QK_K;
    constexpr int blocks_per_warp = warp_size / groups;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane % groups;
    float sums[N][2] = {};

    const bool native = weight_row_stride < 0;
    const int stride = native ? -weight_row_stride : weight_row_stride;
    for (int k = warp * blocks_per_warp + lane / groups; k < blocks_per_row; k += warps * blocks_per_warp) {
        const int a = native ? muse38kn_weight::packed_block_index<1>(k, row, stride) : row*stride + k;
        const int b = native ? muse38kn_weight::packed_block_index<1>(k, row + 1, stride) : a + stride;
        const iq1m_fragment decoded[2] = {decode_iq1m(weights[a], group), decode_iq1m(weights[b], group)};
        const block_q8_1 * activation = activations + k * (QK_K / QK8_1) + group;
        #pragma unroll
        for (int token = 0; token < N; ++token) {
            const block_q8_1 & y = activation[token * q8_token_stride];
            int dots[2][2] = {};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q8 = get_int_b4(y.qs, i);
                dots[0][i / 4] = ggml_cuda_dp4a(decoded[0].values[i], q8, dots[0][i / 4]);
                dots[1][i / 4] = ggml_cuda_dp4a(decoded[1].values[i], q8, dots[1][i / 4]);
            }
            const float activation_scale = __low2float(y.ds);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                // These eighth-integer sums and products are exact at the IQ1_M and Q8_1 ranges.
                const float left = 0.125f * dots[r][0];
                const float right = 0.125f * dots[r][1];
                const float d = decoded[r].block_scale * activation_scale;
                sums[token][r] += d * (left * decoded[r].low_scale + right * decoded[r].high_scale);
            }
        }
    }

    __shared__ float partial[warps - 1][N][2][warp_size];
    if (warp != 0) {
        #pragma unroll
        for (int token = 0; token < N; ++token) {
            partial[warp - 1][token][0][lane] = sums[token][0];
            partial[warp - 1][token][1][lane] = sums[token][1];
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }

    #pragma unroll
    for (int token = 0; token < N; ++token) {
        float first = sums[token][0];
        float second = sums[token][1];
        #pragma unroll
        for (int w = 0; w < warps - 1; ++w) {
            first += partial[w][token][0][lane];
            second += partial[w][token][1][lane];
        }
        first = warp_reduce_sum<warp_size, true>(first);
        second = warp_reduce_sum<warp_size>(second);
        if (lane == 0) {
            dst[token * dst_token_stride + row] = first;
        } else if (lane == 1) {
            dst[token * dst_token_stride + row + 1] = second;
        }
    }
}

template<int N>
static __global__ void __launch_bounds__(N <= 4 ? 128 : 64, N <= 4 ? 6 : 10)
iq1m_small(const block_iq1_m * __restrict__ weights, const block_q8_1 * __restrict__ activations,
           float * __restrict__ dst, int weight_row_stride, int q8_token_stride, int dst_token_stride) {
    ggml_cuda_pdl_sync();
    iq1m_small_tile<N>(weights, activations, dst, weight_row_stride, q8_token_stride,
                       dst_token_stride, 2*blockIdx.x);
}

inline bool launch_iq1m_small(const void * weights, const void * q8, float * dst, int nrows,
                             int weight_row_stride, int q8_token_stride, int dst_token_stride, int ncols,
                             cudaStream_t stream) {
    if ((nrows != 4096 && nrows != 19968) || ncols < 2 || ncols > 8 ||
        (weight_row_stride < 6656 / QK_K && weight_row_stride != -(6656 / QK_K)) ||
        q8_token_stride < 6656 / QK8_1 || dst_token_stride < nrows) {
        return false;
    }
    const dim3 grid(nrows / 2);
    #define MUSE_IQ1M_SMALL_LAUNCH(N) \
        iq1m_small<N><<<grid, dim3(32, N <= 4 ? 4 : 2), 0, stream>>>( \
            static_cast<const block_iq1_m *>(weights), static_cast<const block_q8_1 *>(q8), dst, \
            weight_row_stride, q8_token_stride, dst_token_stride)
    switch (ncols) {
        case 2: MUSE_IQ1M_SMALL_LAUNCH(2); break;
        case 3: MUSE_IQ1M_SMALL_LAUNCH(3); break;
        case 4: MUSE_IQ1M_SMALL_LAUNCH(4); break;
        case 5: MUSE_IQ1M_SMALL_LAUNCH(5); break;
        case 6: MUSE_IQ1M_SMALL_LAUNCH(6); break;
        case 7: MUSE_IQ1M_SMALL_LAUNCH(7); break;
        case 8: MUSE_IQ1M_SMALL_LAUNCH(8); break;
    }
    #undef MUSE_IQ1M_SMALL_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace muse_38f
