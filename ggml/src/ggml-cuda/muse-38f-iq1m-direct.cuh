#pragma once
#include "muse-38f-iq1m-wide.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "muse-38kn-weight.cuh"

// Fused IQ1_M -> FP16 MMA for wide verification. The 38d reference first
// expands the entire matrix for cuBLAS. Here only a pair of 16x256 weight
// tiles per warp is staged, and each decoded fragment feeds both panels.
namespace muse_38f::iq1m_direct {

constexpr int inputs = 6656;
constexpr int steps = inputs / 16;
constexpr int tile_bytes = 16*sizeof(block_iq1_m);
static_assert(sizeof(block_iq1_m) == 56 && steps == 416);

static __global__ void pack(const float2 * __restrict__ x, uint4 * __restrict__ y, int n) {
    const int lane = threadIdx.x, col = lane / 4;
    const int off = col*(inputs/2) + blockIdx.x*8 + lane%4;
    const float2 a = x[off], b = x[off + 4];
    const float2 c = col+8 < n ? x[off + 4*inputs]     : make_float2(0, 0);
    const float2 d = col+8 < n ? x[off + 4*inputs + 4] : make_float2(0, 0);
    y[blockIdx.x*32 + lane] = make_uint4(iq1m_pair_bits<half>(a.x, a.y), iq1m_pair_bits<half>(b.x, b.y),
                                          iq1m_pair_bits<half>(c.x, c.y), iq1m_pair_bits<half>(d.x, d.y));
}

#if defined(CP_ASYNC_AVAILABLE)
static __device__ __forceinline__ void stage(unsigned dst, const block_iq1_m * first) {
    // 16 contiguous row fragments of seven uint2 words each.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int index = i*32 + threadIdx.x;
        if (index < 16*7) {
            const auto * row = first + (index/7)*(inputs/256);
            const auto * src = reinterpret_cast<const uint2 *>(row) + (index%7);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                         "r"(dst + index*8), "l"(src) : "memory");
        }
    }
    cp_async_commit_group();
}

static __device__ __forceinline__ void stage_selected(unsigned dst, const block_iq1_m * tile,
                                                        int unit, bool native) {
    if (native) {
        const auto * src = reinterpret_cast<const char *>(tile + unit*16);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int index = i*32 + threadIdx.x;
            if (index < tile_bytes/16) {
                cp_async_cg_16<0>(dst + index*16, src + index*16);
            }
        }
        cp_async_commit_group();
    } else {
        stage(dst, tile + unit);
    }
}

struct metadata {
    uint32_t lo;
    uint32_t hi;
    float d;
};

static __device__ __forceinline__ metadata scales(const block_iq1_m * w) {
    const auto sc = *reinterpret_cast<const uint2 *>(w->scales);
    iq1m_scale_t scale;
    scale.u16 = uint16_t(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) |
                         ((sc.y >>  4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
    return {sc.x, sc.y, __half2float(scale.f16)};
}

static __device__ __forceinline__ half2 pair(unsigned code, int sign, float d, int shift) {
    const unsigned grid = iq1s_grid_gpu[code] >> shift;
    const float delta = sign ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;
    return __floats2half2_rn(d*(int(grid & 15u) + delta), d*(int((grid >> 8) & 15u) + delta));
}

static __device__ __forceinline__ void weights(const block_iq1_m * w, metadata sc, int k,
                                               int shift, half2 & first, half2 & second) {
    const unsigned raw = k < 8 ? sc.lo : sc.hi;
    const int bits = 16*((k/4)%2) + 3*(k%4);
    const float d = sc.d*(2*int((raw >> bits) & 7u) + 1);
    const unsigned high = w->qh[k];
    const unsigned low = reinterpret_cast<const uint16_t *>(w->qs)[k];
    first  = pair((low & 255u) | ((high & 7u) << 8), high & 8u, d, shift);
    second = pair((low >> 8) | ((high & 112u) << 4), high & 128u, d, shift);
}

static __device__ __forceinline__ half2 halves(unsigned v) {
    return __half2(__half2_raw{uint16_t(v), uint16_t(v >> 16)});
}
#endif

template<int Splits>
static __device__ __forceinline__ void matmul_tile(
        const block_iq1_m * __restrict__ w, const uint4 * __restrict__ x,
        float * __restrict__ y, int rows, int n, int row, bool native = false) {
#if defined(CP_ASYNC_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int span = Splits == 3 ? 140 : steps/Splits;
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int begin = warp*span;
    const int end = min(steps, begin + span);
    const int first = begin/16, last = (end-1)/16;
    __shared__ __align__(16) block_iq1_m ring[Splits][2][16];
    const unsigned sm = ggml_cuda_cvta_generic_to_shared(&ring[warp][0][0]);
    const auto * base = w + row*(inputs/256);
    stage_selected(sm, base, first, native);
    tile<16,4,half2> acc[2];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        acc[g].x[0] = acc[g].x[1] = __float2half2_rn(0);
    }
    const int shift = 16*(lane%2) + 4*((lane/2)%2);
    #pragma unroll 1
    for (int unit = first; unit <= last; ++unit) {
        const int slot = (unit-first)%2;
        if (unit != last) {
            stage_selected(sm + (1-slot)*tile_bytes, base, unit + 1, native);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncwarp();
        const auto * a = &ring[warp][slot][lane/4];
        const auto * b = a + 8;
        const metadata scale_a = scales(a), scale_b = scales(b);
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            const int step = unit*16 + k;
            if (step < begin || step >= end) continue;
            const uint4 v = x[32*step + lane];
            tile<16,8,half2> weight;
            weights(a, scale_a, k, shift, weight.x[0], weight.x[2]);
            weights(b, scale_b, k, shift, weight.x[1], weight.x[3]);
            tile<8,8,half2> in;
            in.x[0] = halves(v.x); in.x[1] = halves(v.y);
            mma(acc[0], weight, in);
            in.x[0] = halves(v.z); in.x[1] = halves(v.w);
            mma(acc[1], weight, in);
        }
        __syncwarp();
    }
    if constexpr (Splits > 1) {
        __shared__ half2 partial[Splits-1][2][2][32];
        if (warp > 0) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                partial[warp-1][g][0][lane] = acc[g].x[0];
                partial[warp-1][g][1][lane] = acc[g].x[1];
            }
        }
        __syncthreads();
        if (warp != 0) return;
        #pragma unroll
        for (int other = 0; other < Splits-1; ++other) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                acc[g].x[0] = __hadd2(acc[g].x[0], partial[other][g][0][lane]);
                acc[g].x[1] = __hadd2(acc[g].x[1], partial[other][g][1][lane]);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int col = g*8 + 2*(lane%4);
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int line = row + lane/4 + 8*part;
            const float2 v = __half22float2(acc[g].x[part]);
            if (col < n) y[col*rows + line] = v.x;
            if (col+1 < n) y[(col+1)*rows + line] = v.y;
        }
    }
#else
    GGML_UNUSED_VARS(w, x, y, rows, n, row, native);
    NO_DEVICE_CODE;
#endif
}

template<int Splits>
static __global__ void __launch_bounds__(32*Splits) matmul(
        const block_iq1_m * __restrict__ w, const uint4 * __restrict__ x,
        float * __restrict__ y, int rows, int n, bool native) {
    matmul_tile<Splits>(w, x, y, rows, n, blockIdx.x*16, native);
}

// Both the standalone and fused FP16 paths must match the same reference.
inline bool compatible(ggml_backend_cuda_context & ctx, cublasHandle_t blas) {
    if (ggml_cuda_info().devices[ctx.device].nsm != 28 ||
        ctx.cublas_workspace_sizes[ctx.device] != 4*1024*1024) return false;
    static const bool known = [blas] {
        int version = 0;
        return cublasGetVersion(blas, &version) == CUBLAS_STATUS_SUCCESS && version == 130300;
    }();
    return known;
}

inline bool run(ggml_backend_cuda_context & ctx, cublasHandle_t blas, const ggml_tensor * w,
                const ggml_tensor * x, ggml_tensor * y) {
    const int m = int(w->ne[1]), n = int(x->ne[1]);
    // These partitions reproduce the pinned 3060 FP16 GEMM reduction for
    // the normal 4 MiB workspace. They are not a cuBLAS API guarantee.
    if (w->ne[0] != inputs || (m != 4096 && m != 19968) || n < 9 || n > 16 ||
        (uintptr_t(w->data) & 7u) || !compatible(ctx, blas)) return false;
    ggml_cuda_pool_alloc<uint4> act(ctx.pool(), steps*32);
    const auto stream = ctx.stream();
    pack<<<steps, 32, 0, stream>>>(static_cast<const float2 *>(x->data), act.get(), n);
    CUDA_CHECK(cudaGetLastError());
    const auto * weights = static_cast<const block_iq1_m *>(w->data);
    auto * dst = static_cast<float *>(y->data);
    const bool native = muse38kn_weight::live(w);
    if (m == 4096 && n <= 12) {
        matmul<1><<<m/16, 32, 0, stream>>>(weights, act.get(), dst, m, n, native);
    } else if (m == 19968 && n == 16) {
        matmul<3><<<m/16, dim3(32,3), 0, stream>>>(weights, act.get(), dst, m, n, native);
    } else {
        matmul<2><<<m/16, dim3(32,2), 0, stream>>>(weights, act.get(), dst, m, n, native);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
} // namespace muse_38f::iq1m_direct
