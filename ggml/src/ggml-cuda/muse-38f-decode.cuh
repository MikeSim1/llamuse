#pragma once
#include "mma.cuh"
#include "quantize-unpack.cuh"
#include "muse-38g-register.cuh"

// Canonical GGUF blocks to one lane's K32 MMA fragment. No persistent repack,
// no additional weight cache. Included from mmq.cu after the ggml MMQ helpers.
namespace muse_38f::dense {

template<ggml_type T> struct layout;
#define MUSE_DENSE_LAYOUT(TYPE, BLOCK) \
    template<> struct layout<GGML_TYPE_##TYPE> { using block = BLOCK; };
MUSE_DENSE_LAYOUT(IQ2_XXS, block_iq2_xxs)
MUSE_DENSE_LAYOUT(IQ2_XS,  block_iq2_xs)
MUSE_DENSE_LAYOUT(IQ1_S,   block_iq1_s)
MUSE_DENSE_LAYOUT(IQ4_XS,  block_iq4_xs)
MUSE_DENSE_LAYOUT(Q2_K,    block_q2_K)
MUSE_DENSE_LAYOUT(Q3_K,    block_q3_K)
MUSE_DENSE_LAYOUT(Q2_0,    block_q2_0)
#undef MUSE_DENSE_LAYOUT

struct fragment {
    int2 codes;
    float2 d; // one multiplier per 16 values for IQ2_XS and Q3_K, scale and offset for IQ1_S
};

#if defined(CP_ASYNC_AVAILABLE)
// Codebooks produce eight adjacent int8 values per lane. Exchange the two
// register halves in each four-lane group to form the K16-separated MMA
// operands. Each grid entry is looked up once, even for a two-panel matmul.
static __device__ __forceinline__ int2 distribute(int lo, int hi, int t) {
    const int peer = __shfl_xor_sync(0xffffffffu, (t & 1) ? lo : hi, 1);
    const int a = (t & 1) ? peer : lo;
    const int b = (t & 1) ? hi : peer;
    const int cross = __shfl_xor_sync(0xffffffffu, (t & 2) ? a : b, 2);
    return (t & 2) ? make_int2(cross, b) : make_int2(a, cross);
}

template<bool Vector = false>
static __device__ __forceinline__ int2 signed_grid(const uint2 grid, unsigned pattern, int t) {
    if constexpr (Vector) {
        const auto mask = __ldg(reinterpret_cast<const uint2 *>(ksigns64) + (pattern & 127u));
        return distribute(__vsub4(grid.x ^ mask.x, mask.x), __vsub4(grid.y ^ mask.y, mask.y), t);
    } else {
        const unsigned signs = unpack_ksigns(pattern);
        const unsigned lo = __vcmpne4(signs & 0x08040201u, 0);
        const unsigned hi = __vcmpne4(signs & 0x80402010u, 0);
        return distribute(__vsub4(grid.x ^ lo, lo), __vsub4(grid.y ^ hi, hi), t);
    }
}

static __device__ __forceinline__ int q20_bytes(unsigned byte) {
    // Map four consecutive two-bit codes to {-1, 0, 1, 2}.
    const unsigned indices = (byte & 3) | ((byte & 12) << 2) | ((byte & 48) << 4) | ((byte & 192) << 6);
    return __byte_perm(0x020100ffu, 0x020100ffu, indices);
}

template<bool Vector = false>
static __device__ __forceinline__ fragment iq2xs_fragment(int code, int sc, float d, int t) {
    const auto * table = reinterpret_cast<const uint2 *>(iq2xs_grid) + (code & 511);
    const uint2 grid = Vector ? __ldg(table) : *table;
    return {signed_grid<Vector>(grid, code >> 9, t),
            make_float2(((sc & 15)*d + d/2)/4, ((sc >> 4)*d + d/2)/4)};
}

template<ggml_type T, bool Vector = false>
static __device__ __forceinline__ fragment decode(const typename layout<T>::block * p, int s, int t) {
    if constexpr (T == GGML_TYPE_IQ2_XXS) {
        const unsigned flags = get_int_b2(p->qs, 2*s + 1);
        const int code = reinterpret_cast<const uint8_t *>(p->qs)[8*s + t];
        const auto * table = reinterpret_cast<const uint2 *>(iq2xxs_grid) + code;
        const uint2 grid = Vector ? __ldg(table) : *table;
        const float d = __half2float(p->d) * int((flags >> 27) | 1u) / 8;
        return {signed_grid<Vector>(grid, flags >> (7*t), t), make_float2(d, 0)};
    } else if constexpr (T == GGML_TYPE_IQ2_XS) {
        const int code = p->qs[4*s + t];
        const int sc = p->scales[s];
        const float d = __half2float(p->d);
        return iq2xs_fragment<Vector>(code, sc, d, t);
    } else if constexpr (T == GGML_TYPE_IQ1_S) {
        const int flags = p->qh[s];
        const int grid = iq1s_grid_gpu[p->qs[4*s+t] | (((flags >> (3*t)) & 7) << 8)];
        const float d = __half2float(p->d) * (((flags >> 11) & 14) + 1);
        const float shift = (flags & 32768) ? -1.0f - IQ1S_DELTA : -1.0f + IQ1S_DELTA;
        return {distribute(grid & 0x0f0f0f0f, (grid >> 4) & 0x0f0f0f0f, t),
                __half22float2(make_half2(d, d*shift))};
    } else if constexpr (T == GGML_TYPE_Q2_0) {
        static_assert(QK2_0 == 64);
        const auto & b = p[s/2];
        const auto * q = b.qs + 8*(s%2) + t;
        return {make_int2(q20_bytes(q[0]), q20_bytes(q[4])), make_float2(__half2float(b.d), 0)};
    } else if constexpr (T == GGML_TYPE_IQ4_XS) {
        const int2 q = get_int_from_table_16(get_int_b4(p->qs, 4*s+t), kvalues_iq4nl);
        const int lo = (p->scales_l[s/2] >> (4*(s%2))) & 15;
        const int hi = ((p->scales_h >> (2*s)) & 3) << 4;
        return {q, make_float2(__half2float(p->d) * ((lo | hi) - 32), 0)};
    } else {
        static_assert(T == GGML_TYPE_Q3_K);
        const int base = 8*(s/4) + t, shift = 2*(s%4);
        const int low0 = (get_int_b2(p->qs, base  ) >> shift) & 0x03030303;
        const int low1 = (get_int_b2(p->qs, base+4) >> shift) & 0x03030303;
        const int high0 = ((get_int_b2(p->hmask, t  ) >> s) << 2) & 0x04040404;
        const int high1 = ((get_int_b2(p->hmask, t+4) >> s) << 2) & 0x04040404;
        const unsigned scales = unpack_scales_q3_K(p->scales, s/2) >> (16*(s%2));
        const float d = __half2float(p->d);
        return {make_int2(__vsub4(low0 | high0, 0x04040404), __vsub4(low1 | high1, 0x04040404)),
                make_float2(d*int8_t(scales), d*int8_t(scales >> 8))};
    }
}

using result = ggml_cuda_mma::tile<16, 8, int>;

static __device__ __forceinline__ result dot32(int2 a, int2 b, int2 q) {
    ggml_cuda_mma::tile<16,8,int> w;
    ggml_cuda_mma::tile<8,8,int> x;
    w.x[0] = a.x; w.x[1] = b.x; w.x[2] = a.y; w.x[3] = b.y;
    x.x[0] = q.x; x.x[1] = q.y;
    result out;
    ggml_cuda_mma::mma(out, w, x);
    return out;
}

static __device__ __forceinline__ result dot16(int a, int b, int q) {
    ggml_cuda_mma::tile<16,4,int> w;
    ggml_cuda_mma::tile<8,4,int> x;
    w.x[0] = a; w.x[1] = b;
    x.x[0] = q;
    result out;
    ggml_cuda_mma::mma(out, w, x);
    return out;
}

template<ggml_type T, int Panels, bool Register = false, bool Vector = false>
static __device__ __forceinline__ void accumulate(
        const typename layout<T>::block * row0, const typename layout<T>::block * row1,
        const int4 * act, float (&sum)[Panels][4]) {
    const int t = threadIdx.x % 4;
    [[maybe_unused]] int2 codes0, codes1;
    [[maybe_unused]] float scale0 = 0.0f, scale1 = 0.0f;
    if constexpr (Register) {
        static_assert(T == GGML_TYPE_IQ2_XS);
        scale0 = __half2float(row0->d);
        scale1 = __half2float(row1->d);
    }
    // Keep both K32 halves of the same activation load together. On the
    // pinned toolchain unrolling one at a time changes FP32 contraction.
    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        fragment a, b;
        if constexpr (Register) {
            if (s % 2 == 0) {
                codes0 = muse_38g_register::iq2xs_pair(row0->qs + 4*s, t);
                codes1 = muse_38g_register::iq2xs_pair(row1->qs + 4*s, t);
            }
            a = iq2xs_fragment<Vector>(s % 2 == 0 ? codes0.x : codes0.y, row0->scales[s], scale0, t);
            b = iq2xs_fragment<Vector>(s % 2 == 0 ? codes1.x : codes1.y, row1->scales[s], scale1, t);
        } else {
            a = decode<T, Vector>(row0, s, t);
            b = decode<T, Vector>(row1, s, t);
        }
        #pragma unroll
        for (int g = 0; g < Panels; ++g) {
            const int4 * panel = act + g*MMQ_FEW_Q8_1_INT4;
            const int4 values = panel[32*(s/2) + (threadIdx.x & 31)];
            const int2 q = s%2 == 0 ? make_int2(values.x,values.y) : make_int2(values.z,values.w);
            const int4 scales = panel[128 + 4*t + s/2];
            const int d0 = s%2 == 0 ? scales.x : scales.z;
            const int d1 = s%2 == 0 ? scales.y : scales.w;
            // Preserve the exact FP32 operation order and intermediate half
            // rounding of each reference MMQ vec_dot implementation.
            if constexpr (T == GGML_TYPE_IQ2_XS || T == GGML_TYPE_Q3_K) {
                const result c0 = dot16(a.codes.x, b.codes.x, q.x);
                const result c1 = dot16(a.codes.y, b.codes.y, q.y);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 dx = i < 2 ? a.d : b.d;
                    const float dy = __int_as_float(i%2 == 0 ? d0 : d1);
                    sum[g][i] += dy*(c0.x[i]*dx.x + c1.x[i]*dx.y);
                }
            } else {
                const result c = dot32(a.codes, b.codes, q);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 dx = i < 2 ? a.d : b.d;
                    const int ds = i%2 == 0 ? d0 : d1;
                    if constexpr (T == GGML_TYPE_IQ1_S) {
                        const float2 dy = __half22float2(__half2(__half2_raw{uint16_t(ds), uint16_t(unsigned(ds) >> 16)}));
                        sum[g][i] += dx.x*dy.x*c.x[i];
                        sum[g][i] += dx.y*dy.y;
                    } else {
                        sum[g][i] += c.x[i]*dx.x*__int_as_float(ds);
                    }
                }
            }
        }
    }
}
#endif // CP_ASYNC_AVAILABLE
} // namespace muse_38f::dense
