#pragma once
#include "mma.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

namespace muse_38f {

#if defined(CP_ASYNC_AVAILABLE)
static __device__ __forceinline__ ggml_cuda_mma::tile<16, 8, int> pair_q3_mma16(int lo, int hi, int activation) {
    ggml_cuda_mma::tile<16, 4, int> a;
    ggml_cuda_mma::tile<8, 4, int> b;
    ggml_cuda_mma::tile<16, 8, int> out;
    a.x[0] = lo;
    a.x[1] = hi;
    b.x[0] = activation;
    ggml_cuda_mma::mma(out, a, b);
    return out;
}

static __device__ __forceinline__ int pair_q3_decode4(uint32_t low, uint32_t high, int subblock) {
    const uint32_t lo = (low >> (2 * (subblock % 4))) & 0x03030303u;
    const uint32_t hi = ((high >> subblock) & 0x01010101u) << 2;
    // The bias is less than 128 and the codes are at most seven, so bytes cannot carry.
    return ((lo | hi) + 0x7c7c7c7cu) ^ 0x80808080u;
}

template<int NB>
static __device__ __forceinline__ void pair_q3_unit(const block_q3_K * row0, const block_q3_K * row1,
                                                    const int4 * activation, float (&sum)[NB][4], int lane) {
    const block_q3_K * rows[2] = {row0, row1};
    const int quad_lane = lane % 4;
    uint32_t high[2][2];
    uint32_t scales[2][4];
    float d[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        high[r][0] = get_int_b2(rows[r]->hmask, quad_lane);
        high[r][1] = get_int_b2(rows[r]->hmask + 16, quad_lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            scales[r][s] = unpack_scales_q3_K(rows[r]->scales, s);
        }
        d[r] = __half2float(rows[r]->d);
    }

    float partial[NB][4] = {};
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t low[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            low[r][0] = get_int_b2(rows[r]->qs + 32 * half, quad_lane);
            low[r][1] = get_int_b2(rows[r]->qs + 32 * half + 16, quad_lane);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4 * half + j;
            const int a00 = pair_q3_decode4(low[0][0], high[0][0], s);
            const int a01 = pair_q3_decode4(low[0][1], high[0][1], s);
            const int a10 = pair_q3_decode4(low[1][0], high[1][0], s);
            const int a11 = pair_q3_decode4(low[1][1], high[1][1], s);
            const uint32_t sc0 = scales[0][s / 2] >> (16 * (s % 2));
            const uint32_t sc1 = scales[1][s / 2] >> (16 * (s % 2));
            const int sc00 = static_cast<int8_t>(sc0);
            const int sc01 = static_cast<int8_t>(sc0 >> 8);
            const int sc10 = static_cast<int8_t>(sc1);
            const int sc11 = static_cast<int8_t>(sc1 >> 8);
            #pragma unroll
            for (int c = 0; c < NB; ++c) {
                const int4 * panel = activation + c * MMQ_FEW_Q8_1_INT4;
                const int4 q = panel[(s / 2) * 32 + lane];
                const int4 scales_y = panel[128 + 4 * quad_lane + s / 2];
                const auto low_dot = pair_q3_mma16(a00, a10, s % 2 ? q.z : q.x);
                const auto high_dot = pair_q3_mma16(a01, a11, s % 2 ? q.w : q.y);
                const float ds0 = __int_as_float(s % 2 ? scales_y.z : scales_y.x);
                const float ds1 = __int_as_float(s % 2 ? scales_y.w : scales_y.y);
                partial[c][0] += ds0 * float(low_dot.x[0] * sc00 + high_dot.x[0] * sc01);
                partial[c][1] += ds1 * float(low_dot.x[1] * sc00 + high_dot.x[1] * sc01);
                partial[c][2] += ds0 * float(low_dot.x[2] * sc10 + high_dot.x[2] * sc11);
                partial[c][3] += ds1 * float(low_dot.x[3] * sc10 + high_dot.x[3] * sc11);
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            sum[c][p] += d[p / 2] * partial[c][p];
        }
    }
}
#endif

template<int NB, int Warps = 2>
static __device__ __forceinline__ void pair_q3_tile(const void * __restrict__ weights,
                                                   const int4 * __restrict__ activation,
                                                   float * __restrict__ output, int N, unsigned row_tile,
                                                   bool native = false) {
    static_assert(NB == 1 || NB == 2);
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int M = 19968;
    constexpr int units = 6656 / QK_K;
    // Match the reference's four K partitions. With two panels it processes a 32-row tile with one unit per stage.
    constexpr int stage = NB == 1 ? 2 : 1;
    static_assert(units % stage == 0);
    static_assert(Warps >= 2 && Warps <= 4);
    constexpr int groups = (4 + Warps - 1) / Warps;
    const int warp = threadIdx.x / 32 + threadIdx.y;
    const int lane = threadIdx.x % 32;
    const int row = 16 * row_tile + lane / 4;
    const auto * src = static_cast<const char *>(weights);
    const int stride = native ? -units : units;
    float partial[groups][NB][4] = {};
    #pragma unroll
    for (int group = 0; group < groups; ++group) {
        if (warp + Warps * group >= 4) break;
        #pragma unroll 1
        for (int k = (warp + Warps * group) * stage; k < units; k += 4 * stage) {
            #pragma unroll
            for (int step = 0; step < stage; ++step) {
                const int unit = k + step;
                const int4 * a = activation + unit * NB * MMQ_FEW_Q8_1_INT4;
                const auto * first = muse38kn_mmq_block<block_q3_K>(src, unit, row, stride);
                const auto * second = muse38kn_mmq_block<block_q3_K>(src, unit, row + 8, stride);
                pair_q3_unit<NB>(first, second, a, partial[group], lane);
            }
        }
    }

    __shared__ float other[Warps == 4 ? 3 : 2][NB][4][32];
    if (warp != 0) {
        #pragma unroll
        for (int group = 0; group < groups; ++group) {
            if (warp + Warps * group >= 4) break;
            #pragma unroll
            for (int c = 0; c < NB; ++c) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    other[warp - 1 + (Warps - 1)*group][c][p][lane] = partial[group][c][p];
                }
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float value = partial[0][c][p];
                value += other[0][c][p][lane];
                if constexpr (Warps == 2) value += partial[1][c][p];
                else value += other[1][c][p][lane];
                if constexpr (Warps == 3) value += partial[1][c][p];
                else value += other[Warps == 2 ? 1 : 2][c][p][lane];
                const int col = 8 * c + 2 * (lane % 4) + p % 2;
                if (col < N) {
                    output[col * M + row + (p / 2) * 8] = value;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(weights, activation, output, N, row_tile, native);
    NO_DEVICE_CODE;
#endif
}

} // namespace muse_38f
