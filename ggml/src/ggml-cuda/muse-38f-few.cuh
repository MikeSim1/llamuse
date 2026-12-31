#pragma once

#include <cstddef>
#include "muse-38g.h"
#include "muse-38g-register.cuh"
#include "muse-next/verify/head.cuh"
#include "muse-38kn-weight.cuh"

// Included by mmq-few.cu after the Few-row MMQ helpers.
namespace muse_38f_few {

struct output_store {
    __device__ __forceinline__ output_store(muse_verify::head_transform, muse_verify::winner *, int, int) {}
    __device__ __forceinline__ void operator()(float * dst, int col, int rows, int row, float value) {
        dst[size_t(col)*rows + row] = value;
    }
    __device__ __forceinline__ void finish() {}
};

#if defined(CP_ASYNC_AVAILABLE)
// IQ4_XS blocks are 136 bytes, so every metadata word and code word
// is naturally 32-bit aligned at every permitted row and K offset.
template<int Groups, bool Register>
static __device__ __forceinline__ void iq4_xs_dot(
        const char * const (&weights)[2], const mmq_few_y_frag (&y)[Groups], float (&sum)[Groups][4]) {
    const int lane = threadIdx.x % 4;
    uint32_t scales_h[2], scales_l[2];
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const auto * block = reinterpret_cast<const uint32_t *>(weights[r]);
        uint2 metadata;
        if constexpr (Register) {
            metadata = __ldg(reinterpret_cast<const uint2 *>(block));
        } else {
            metadata = make_uint2(__ldg(block), __ldg(block + 1));
        }
        d[r] = __half2float(__ushort_as_half(uint16_t(metadata.x)));
        scales_h[r] = metadata.x >> 16;
        scales_l[r] = metadata.y;
    }

    float partial[Groups][4] = {};
    [[maybe_unused]] int2 staged[2];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2], hi[2], scales[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto * block = reinterpret_cast<const uint32_t *>(weights[r]);
            const auto * codes = reinterpret_cast<const int *>(block + 2);
            int packed;
            if constexpr (Register) {
                if (s % 2 == 0) {
                    staged[r] = muse_38g_register::iq4_pair(codes + 4*s, lane);
                }
                packed = s % 2 == 0 ? staged[r].x : staged[r].y;
            } else {
                packed = __ldg(codes + 4*s + lane);
            }
            const int2 q = get_int_from_table_16(packed, kvalues_iq4nl);
            lo[r] = q.x;
            hi[r] = q.y;
            scales[r] = int(((scales_l[r] >> (4*s)) & 15u) | (((scales_h[r] >> (2*s)) & 3u) << 4)) - 32;
        }
        mmq_few_mma_add<GGML_TYPE_IQ4_XS>(lo, hi, scales, y, s, partial);
    }
    mmq_few_add_scaled(sum, d, partial);
}
#endif

template<ggml_type Type, int Groups, int Tiles, bool Register, bool Head = false, bool Native = false>
__launch_bounds__(MMQ_FEW_NWARPS*WARP_SIZE, (Tiles == 1 ? 6 : 3))
static __global__ void project(
        const char * __restrict__ weights, const int4 * __restrict__ activation, float * __restrict__ output,
        int units, int rows, int cols, muse_verify::head_transform transform, muse_verify::winner * winners) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int warps = MMQ_FEW_NWARPS;
    constexpr int stage = mmq_few_nunits_stage(Type, Groups, Tiles, false);
    constexpr int block_bytes = mmq_few_unit_size_of<Type>();
    static_assert(Type == GGML_TYPE_IQ4_XS || Type == GGML_TYPE_Q3_K);
    static_assert(warps == 4 && MMQ_FEW_NROWS == 16);
    static_assert(sizeof(block_iq4_xs) == 136 && offsetof(block_iq4_xs, qs) == 8);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = blockIdx.x*Tiles*MMQ_FEW_NROWS;
    const size_t row_bytes = units*block_bytes;

    // The panel and warp partitions match the dispatched MMQ-few variant.
    // Each warp reads its canonical IQ4_XS or Q3_K blocks directly.
    float sum[Tiles][Groups][4] = {};
#pragma unroll 1
    for (int unit = warp*stage; unit < units; unit += warps*stage) {
#pragma unroll
        for (int k = 0; k < stage; ++k) {
            mmq_few_y_frag y[Groups];
            const int u = unit + k;
#pragma unroll
            for (int c = 0; c < Groups; ++c) {
                mmq_few_load_y(y[c], activation + (u*Groups + c)*MMQ_FEW_Q8_1_INT4);
            }
#pragma unroll
            for (int m = 0; m < Tiles; ++m) {
                const int r = row0 + m*MMQ_FEW_NROWS + lane/4;
                constexpr int group = muse38kn_weight::grouped_units(block_bytes);
                const char * const x[2] = {
                    weights + (Native ? size_t(muse38kn_weight::packed_block_index<group>(u, r, units))*block_bytes
                                      : r*row_bytes + u*block_bytes),
                    weights + (Native ? size_t(muse38kn_weight::packed_block_index<group>(u, r + 8, units))*block_bytes
                                      : (r + 8)*row_bytes + u*block_bytes),
                };
                if constexpr (Type == GGML_TYPE_IQ4_XS) {
                    iq4_xs_dot<Groups, Register>(x, y, sum[m]);
                } else {
                    mmq_few_vec_dot_q3_K(x, y, sum[m]);
                }
            }
        }
    }

    __shared__ float reduction[warps - 1][Tiles][Groups][4][WARP_SIZE];
    if (warp > 0) {
#pragma unroll
        for (int m = 0; m < Tiles; ++m) {
#pragma unroll
            for (int c = 0; c < Groups; ++c) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    reduction[warp - 1][m][c][p][lane] = sum[m][c][p];
                }
            }
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int m = 0; m < Tiles; ++m) {
        using output_type = std::conditional_t<Head, muse_verify::head_epilogue<Groups>, output_store>;
        output_type out{transform, winners, row0/MMQ_FEW_NROWS + m, cols};
#pragma unroll
        for (int c = 0; c < Groups; ++c) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                float value = sum[m][c][p];
#pragma unroll
                for (int w = 0; w < warps - 1; ++w) {
                    value += reduction[w][m][c][p][lane];
                }
                const int r = row0 + m*MMQ_FEW_NROWS + tile<16,8,int>::get_i(p);
                const int col = c*MMQ_FEW_NCOLS + tile<16,8,int>::get_j(p);
                if (col < cols) {
                    out(output, col, rows, r, value);
                }
            }
        }
        out.finish();
    }
#else
    GGML_UNUSED_VARS(weights, activation, output, units, rows, cols, transform, winners);
    NO_DEVICE_CODE;
#endif
}

template<ggml_type Type, int Groups, int Tiles, bool Register, bool Native>
static void launch(const ggml_tensor * weights, const int4 * activation, ggml_tensor * dst, cudaStream_t stream) {
    const int rows = int(weights->ne[1]);
    const dim3 block(WARP_SIZE, MMQ_FEW_NWARPS);
    project<Type, Groups, Tiles, Register, false, Native><<<rows/(MMQ_FEW_NROWS*Tiles), block, 0, stream>>>(
        static_cast<const char *>(weights->data), activation, static_cast<float *>(dst->data),
        int(weights->ne[0])/QK_K, rows, int(dst->ne[1]), {}, nullptr);
}

template<ggml_type Type, bool Register = false, bool Native = false>
static void launch(const ggml_tensor * weights, const int4 * activation, ggml_tensor * dst, int ncg, int nmt, cudaStream_t stream) {
    if (ncg == 1) {
        launch<Type, 1, 1, Register, Native>(weights, activation, dst, stream);
    } else if (nmt == 2) {
        launch<Type, 2, 2, Register, Native>(weights, activation, dst, stream);
    } else {
        launch<Type, 2, 1, Register, Native>(weights, activation, dst, stream);
    }
}

} // namespace muse_38f_few

// Call with the D4 buffer from quantize_mmq_few_q8_1_cuda, without IDs or fusion.
static bool muse_38f_few_project(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, int ncg, cudaStream_t stream) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const ggml_type type = src0->type;
    const int64_t k = src0->ne[0], m = src0->ne[1], n = src1->ne[1];
    if (dev.cc != GGML_CUDA_CC_AMPERE_GA10X || dev.warp_size != WARP_SIZE ||
        ggml_cuda_highest_compiled_arch(dev.cc) != GGML_CUDA_CC_AMPERE_GA10X ||
        (type != GGML_TYPE_IQ4_XS && type != GGML_TYPE_Q3_K) ||
        (k != 4096 && k != 6656 && k != 19968) ||
        (m != 4096 && m != 6656 && m != 19968 && m != 202048) ||
        n < (type == GGML_TYPE_IQ4_XS ? 6 : 3) || n > 16 || ncg != mmq_few_ncg(n) ||
        !src1_q || !ggml_is_matrix(src0) || !ggml_is_matrix(src1) || !ggml_is_matrix(dst) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src1->ne[0] != k || dst->ne[0] != m || dst->ne[1] != n ||
        dst->op != GGML_OP_MUL_MAT || dst->src[0] != src0 || dst->src[1] != src1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
        !src0->data || !src1->data || !dst->data ||
        !ggml_cuda_is_aligned(src0, type == GGML_TYPE_IQ4_XS ? 4 : 2) ||
        !mmq_few_is_constant(src0) || ggml_get_src_scale(dst, 0) ||
        !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, dev.cc)) {
        return false;
    }

    const int nmt = mmq_few_nmt(type, ncg, m, false);
    const int stage = mmq_few_nunits_stage(type, ncg, nmt, false);
    if (m % (MMQ_FEW_NROWS*nmt) != 0 || k % (QK_K*stage) != 0) {
        return false;
    }
    if (muse38kn_weight::live(src0)) {
        if (type == GGML_TYPE_IQ4_XS) {
            muse_38f_few::launch<GGML_TYPE_IQ4_XS, false, true>(src0, src1_q, dst, ncg, nmt, stream);
        } else {
            muse_38f_few::launch<GGML_TYPE_Q3_K, false, true>(src0, src1_q, dst, ncg, nmt, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (type == GGML_TYPE_IQ4_XS) {
        static const bool request_register = muse38g::enabled("MUSE_38G_REGISTER");
        // Each IQ4_XS block is 136 bytes with its codes at offset eight.
        // Eight-byte base alignment covers all rows and K offsets.
        if (request_register && ggml_cuda_is_aligned(src0, 8)) {
            muse_38f_few::launch<GGML_TYPE_IQ4_XS, true>(src0, src1_q, dst, ncg, nmt, stream);
            CUDA_CHECK(cudaGetLastError());
            static const bool reported = [] {
                GGML_LOG_INFO("Muse 38g register IQ4_XS dispatch active\n");
                return true;
            }();
            (void) reported;
            muse_38f::audit(src0, n, "register-iq4");
            return true;
        } else {
            muse_38f_few::launch<GGML_TYPE_IQ4_XS>(src0, src1_q, dst, ncg, nmt, stream);
        }
    } else {
        muse_38f_few::launch<GGML_TYPE_Q3_K>(src0, src1_q, dst, ncg, nmt, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
