#pragma once
#include "muse-38f-plan.h"

#include "muse-38f-iq1m-direct.cuh"

namespace muse_38f::iq1m_prefill {

using iq1m_direct::inputs;
using iq1m_direct::steps;
using iq1m_direct::tile_bytes;
constexpr int block_rows = 16;
constexpr int warp_size = 32;
constexpr int panel_cols = 8;

static __global__ void pack(const float2 * __restrict__ input, uint2 * __restrict__ panels) {
    const int step = blockIdx.x;
    const int panel = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = panel_cols*panel + lane/4;
    const int off = col*(inputs/2) + 8*step + lane%4;
    const float2 lo = input[off], hi = input[off+4];
    panels[(step*gridDim.y + panel)*warp_size + lane] = make_uint2(
        iq1m_pair_bits<half>(lo.x, lo.y), iq1m_pair_bits<half>(hi.x, hi.y));
}

inline void pack_activations(const float * input, uint2 * panels, int cols, cudaStream_t stream) {
    pack<<<dim3(steps, cols/panel_cols), warp_size, 0, stream>>>(
        reinterpret_cast<const float2 *>(input), panels);
}

#if defined(CP_ASYNC_AVAILABLE)
template<int Panels, int Span = steps>
static __device__ __forceinline__ void accumulate(
        const block_iq1_m * __restrict__ w, const uint2 * __restrict__ act,
        int cols, int first_row, int first_panel, int slice, block_iq1_m (&ring)[2][block_rows],
        ggml_cuda_mma::tile<16,4,half2> (&sum)[Panels], bool native = false) {
    using namespace ggml_cuda_mma;
    static_assert(Panels == 4 || Panels == 8);
    const int lane = threadIdx.x;
    const int panel_count = cols/panel_cols;
    const auto * base = w + first_row*(inputs/256);
    const int begin = slice*Span;
    const int end = min(steps, begin + Span);
    const int first = begin/16, last = (end-1)/16;
    const unsigned staging = ggml_cuda_cvta_generic_to_shared(&ring[0][0]);
    iq1m_direct::stage_selected(staging, base, first, native);
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        sum[panel].x[0] = sum[panel].x[1] = __float2half2_rn(0.f);
    }

    const int shift = 16*(lane%2) + 4*((lane/2)%2);
#pragma unroll 1
    for (int unit = first; unit <= last; ++unit) {
        const int slot = (unit-first)%2;
        if (unit < last) {
            iq1m_direct::stage_selected(staging + (1-slot)*tile_bytes, base, unit + 1, native);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncwarp();
        const auto * a = &ring[slot][lane/4];
        const auto * b = a + 8;
        const auto scale_a = iq1m_direct::scales(a);
        const auto scale_b = iq1m_direct::scales(b);

#pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            const int step = 16*unit + k;
            if constexpr (Span != steps) {
                if (step < begin || step >= end) {
                    continue;
                }
            }
            tile<16,8,half2> weight;
            iq1m_direct::weights(a, scale_a, k, shift, weight.x[0], weight.x[2]);
            iq1m_direct::weights(b, scale_b, k, shift, weight.x[1], weight.x[3]);
            const auto * activation = act + (step*panel_count + first_panel)*warp_size + lane;

#pragma unroll
            for (int panel = 0; panel < Panels; ++panel) {
                const uint2 x = __ldg(activation + panel*warp_size);
                tile<8,8,half2> in;
                in.x[0] = iq1m_direct::halves(x.x);
                in.x[1] = iq1m_direct::halves(x.y);
                mma(sum[panel], weight, in);
            }
        }
        __syncwarp();
    }
}

template<int Panels>
static __device__ __forceinline__ void store(
        const ggml_cuda_mma::tile<16,4,half2> (&sum)[Panels],
        float * __restrict__ dst, int rows, int first_row, int first_panel) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        const int col = (first_panel + panel)*panel_cols + 2*(lane%4);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int row = first_row + lane/4 + 8*part;
            const float2 result = __half22float2(sum[panel].x[part]);
            dst[col*rows + row] = result.x;
            dst[(col+1)*rows + row] = result.y;
        }
    }
}

// Sequential path also used from a warp in a paired FFN launch.
template<int Panels>
static __device__ __forceinline__ void project(
        const block_iq1_m * __restrict__ w, const uint2 * __restrict__ act,
        float * __restrict__ dst, int rows, int cols, int first_row, int first_panel,
        block_iq1_m (&ring)[2][block_rows], bool native = false) {
    ggml_cuda_mma::tile<16,4,half2> sum[Panels];
    accumulate<Panels>(w, act, cols, first_row, first_panel, 0, ring, sum, native);
    store(sum, dst, rows, first_row, first_panel);
}
#endif

template<int Panels, int Warps>
static __global__ void __launch_bounds__(warp_size*Warps, 4) matmul(
        const block_iq1_m * __restrict__ weights, const uint2 * __restrict__ act,
        float * __restrict__ dst, int rows, int cols, bool native) {
#if defined(CP_ASYNC_AVAILABLE)
    __shared__ __align__(16) block_iq1_m ring[Warps][2][block_rows];
    const int first_row = (blockIdx.x*Warps + threadIdx.y)*block_rows;
    const int first_panel = blockIdx.y*Panels;
    project<Panels>(weights, act, dst, rows, cols, first_row, first_panel, ring[threadIdx.y], native);
#else
    GGML_UNUSED_VARS(weights, act, dst, rows, cols, native);
    NO_DEVICE_CODE;
#endif
}

template<int Panels, int Warps>
inline void launch(const block_iq1_m * weights, const uint2 * act, float * dst, int rows,
                   int cols, cudaStream_t stream, bool native) {
    const dim3 grid(rows/(block_rows*Warps), cols/(Panels*panel_cols));
    matmul<Panels,Warps><<<grid, dim3(warp_size, Warps), 0, stream>>>(weights, act, dst, rows, cols, native);
}

// Each split owns one contiguous K segment. Apply the FP16 reduction in split order.
template<int Panels, int Splits, int Span>
static __global__ void __launch_bounds__(warp_size*Splits, 3) matmul_k_split(
        const block_iq1_m * __restrict__ weights, const uint2 * __restrict__ act,
        float * __restrict__ dst, int rows, int cols, bool native) {
#if defined(CP_ASYNC_AVAILABLE)
    static_assert((Splits-1)*Span < steps && Splits*Span >= steps);
    __shared__ __align__(16) block_iq1_m ring[Splits][2][block_rows];
    __shared__ half2 partial[Splits-1][Panels][2][warp_size];
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int first_row = blockIdx.x*block_rows;
    const int first_panel = blockIdx.y*Panels;
    ggml_cuda_mma::tile<16,4,half2> sum[Panels];
    accumulate<Panels,Span>(weights, act, cols, first_row, first_panel, warp, ring[warp], sum, native);
    if (warp > 0) {
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            partial[warp-1][panel][0][lane] = sum[panel].x[0];
            partial[warp-1][panel][1][lane] = sum[panel].x[1];
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int split = 0; split < Splits-1; ++split) {
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            sum[panel].x[0] = __hadd2(sum[panel].x[0], partial[split][panel][0][lane]);
            sum[panel].x[1] = __hadd2(sum[panel].x[1], partial[split][panel][1][lane]);
        }
    }
    store(sum, dst, rows, first_row, first_panel);
#else
    GGML_UNUSED_VARS(weights, act, dst, rows, cols, native);
    NO_DEVICE_CODE;
#endif
}

template<int Panels, int Splits, int Span>
inline void launch_k_split(const block_iq1_m * weights, const uint2 * act, float * dst, int rows,
                           int cols, cudaStream_t stream, bool native) {
    const dim3 grid(rows/block_rows, cols/(Panels*panel_cols));
    matmul_k_split<Panels,Splits,Span><<<grid, dim3(warp_size,Splits), 0, stream>>>(
        weights, act, dst, rows, cols, native);
}

inline bool run(ggml_backend_cuda_context & ctx, cublasHandle_t blas, const ggml_tensor * w,
                const ggml_tensor * x, ggml_tensor * y) {
    const int cols = int(x->ne[1]), rows = int(w->ne[1]);
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.cc != GGML_CUDA_CC_AMPERE_GA10X || !iq1m_direct::compatible(ctx, blas) ||
        ggml_cuda_highest_compiled_arch(dev.cc) != GGML_CUDA_CC_AMPERE_GA10X ||
        w->type != GGML_TYPE_IQ1_M || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        w->ne[0] != inputs || x->ne[0] != inputs || (rows != 4096 && rows != 19968) ||
        !prefill_width(cols) || y->ne[0] != rows || y->ne[1] != cols ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(y) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        !w->data || !x->data || !y->data || (uintptr_t(w->data) & 7u) || (uintptr_t(x->data) & 7u)) {
        return false;
    }
    ggml_cuda_pool_alloc<uint2> activations(ctx.pool(), size_t(steps)*cols/panel_cols*warp_size);
    const auto stream = ctx.stream();
    pack_activations(static_cast<const float *>(x->data), activations.get(), cols, stream);
    CUDA_CHECK(cudaGetLastError());
    const auto * weights = static_cast<const block_iq1_m *>(w->data);
    auto * dst = static_cast<float *>(y->data);
    const bool native = muse38kn_weight::live(w);
    if (rows == 4096 && cols == 64) {
        launch_k_split<4,3,140>(weights, activations.get(), dst, rows, cols, stream, native);
    } else if (rows == 4096) {
        launch_k_split<8,5,84>(weights, activations.get(), dst, rows, cols, stream, native);
    } else {
        launch<8,4>(weights, activations.get(), dst, rows, cols, stream, native);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace muse_38f::iq1m_prefill
