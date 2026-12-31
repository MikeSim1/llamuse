#pragma once

#include "common.cuh"
#include "iq-gpu.cuh"
#include "muse-38f-iq1m-wide.cuh"
#include "muse-38f-plan.h"
#include "quantize.cuh"

namespace muse_38f {

enum class pair_layout : uint8_t { invalid, packed, packed_xx, d4, ds4, q2k, iq1m_q8, iq1m_fp16 };
constexpr int pair_inputs = 6656;

inline bool pair_activation_width(int n) {
    return (n >= 2 && n <= 16) || prefill_width(n);
}

inline pair_layout pair_activation_layout(ggml_type type, int n) {
    if (!pair_activation_width(n)) return pair_layout::invalid;
    switch (type) {
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:   return pair_layout::packed;
        case GGML_TYPE_IQ3_XXS: return pair_layout::packed_xx;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_0:    return pair_layout::d4;
        case GGML_TYPE_IQ1_S:   return pair_layout::ds4;
        case GGML_TYPE_Q2_K:    return pair_layout::q2k;
        case GGML_TYPE_IQ1_M:   return n <= 8 ? pair_layout::iq1m_q8 : pair_layout::iq1m_fp16;
        default:               return pair_layout::invalid;
    }
}

inline size_t pair_activation_size(pair_layout layout, int n) {
    if (!pair_activation_width(n)) return 0;
    const size_t panels = (n + 7) / 8;
    switch (layout) {
        case pair_layout::packed:
        case pair_layout::packed_xx:
            return (pair_inputs/256) * panels * 576 * sizeof(uint32_t);
        case pair_layout::d4:
        case pair_layout::ds4:
        case pair_layout::q2k:
            return (pair_inputs/256) * panels * MMQ_FEW_Q8_1_INT4 * sizeof(int4);
        case pair_layout::iq1m_q8:
            return n <= 8 ? (pair_inputs/QK8_1) * size_t(n) * sizeof(block_q8_1) : 0;
        case pair_layout::iq1m_fp16:
            return n >= 9 ? (pair_inputs/16) * panels * 32 * sizeof(uint2) : 0;
        default:
            return 0;
    }
}

namespace pair_pack {

__device__ __forceinline__ bool packed(pair_layout layout) {
    return layout == pair_layout::packed || layout == pair_layout::packed_xx;
}

__device__ __forceinline__ float absolute_max(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ char4 quantize(float4 v, float inverse) {
    return make_char4(roundf(v.x*inverse), roundf(v.y*inverse), roundf(v.z*inverse), roundf(v.w*inverse));
}

__device__ __forceinline__ uint32_t bytes(char4 q) {
    return uint32_t(uint8_t(q.x)) | (uint32_t(uint8_t(q.y)) << 8) |
           (uint32_t(uint8_t(q.z)) << 16) | (uint32_t(uint8_t(q.w)) << 24);
}

__device__ __forceinline__ int sum(char4 q) {
    return int(q.x) + int(q.y) + int(q.z) + int(q.w);
}

__device__ __forceinline__ void write_packed(
        uint32_t *dst, bool xxs, char4 q, float d, int n, int token, int block, int thread) {
    const int group = thread / 8;
    const int lane = thread % 8;
    const int slot = token % 8;
    const int order = xxs ? lane : 2*(lane % 4) + lane/4;
    if (n >= 64) {
        auto *tile = dst + (((token/64)*(pair_inputs/256) + block)*8 + group)*576;
        const int offset = ((token/16)%4)*128 + 16*slot + ((token/8)%2)*2;
        tile[offset + (order/2)*4 + order%2] = bytes(q);
        if (lane == 0) {
            const int scale = ((token/16)%4)*16 + (slot/2)*4 + ((token/8)%2)*2 + token%2;
            reinterpret_cast<float *>(tile + 512)[scale] = d;
        }
        return;
    }

    auto *tile = dst + block*(n <= 8 ? 576 : 1152);
    const int value = 64*group + 8*slot + order;
    const int scale = 512 + 8*group + slot;
    if (n <= 8) {
        tile[value] = bytes(q);
        if (lane == 0) reinterpret_cast<float *>(tile)[scale] = d;
    } else {
        tile[muse_iq::activation_word<true>(value, token/8)] = bytes(q);
        if (lane == 0) reinterpret_cast<float *>(tile)[muse_iq::activation_word<true>(scale, token/8)] = d;
    }
}

__device__ __forceinline__ void write_mmq(
        int4 *dst, pair_layout layout, char4 q, float d, int n, int token, int block, int thread) {
    const int slot = token % 8;
    const int s = thread / 8;
    const int k = thread % 8;
    auto *tile = dst + (block*((n+7)/8) + token/8)*MMQ_FEW_Q8_1_INT4;
    auto *values = reinterpret_cast<char4 *>(tile + 32*(s/2) + 4*slot + k%4);
    values[2*(s%2) + k/4] = q;
    if (layout == pair_layout::q2k) {
        const int lane = thread % 32;
        int local_sum = sum(q);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 2);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 1);
        auto *meta = reinterpret_cast<half *>(tile + 128 + 4*(slot/2) + 2*(thread/32) + slot%2);
        if (lane % 16 == 0) meta[lane/16] = __float2half(d);
        if (lane % 4 == 0 && lane < 24) meta[2 + lane/4] = __float2half(d*float(local_sum));
    } else if (layout == pair_layout::ds4) {
        const int group_sum = warp_reduce_sum<8, true>(sum(q));
        if (k == 0) {
            auto *meta = reinterpret_cast<half2 *>(tile + 128 + 4*(slot/2) + s/2);
            meta[2*(s%2) + slot%2] = make_half2(d, d*group_sum);
        }
    } else if (k == 0) {
        auto *meta = reinterpret_cast<float *>(tile + 128 + 4*(slot/2) + s/2);
        meta[2*(s%2) + slot%2] = d;
    }
}

__device__ __forceinline__ void write_q8(
        block_q8_1 *dst, float4 v, float maximum, int token, int block, int thread) {
    // The MMVQ reference divides each value by d before rounding.
    const float d = maximum / 127.0f;
    char4 q = make_char4(0, 0, 0, 0);
    if (maximum != 0.0f) {
        q = make_char4(roundf(v.x/d), roundf(v.y/d), roundf(v.z/d), roundf(v.w/d));
    }
    const int group_sum = warp_reduce_sum<8, true>(sum(q));
    auto &row = dst[token*(pair_inputs/QK8_1) + 8*block + thread/8];
    reinterpret_cast<char4 *>(row.qs)[thread%8] = q;
    if (thread % 8 == 0) row.ds = make_half2(d, d*group_sum);
}

__device__ __forceinline__ void write_fp16(
        uint32_t *dst, float4 v, int n, int token, int block, int thread) {
    const int index = block*64 + thread;
    const int step = index/4;
    const int pair = (index%2)*2 + (token%8)*4;
    const int high = (index%4)/2;
    const uint32_t lo = iq1m_pair_bits<half>(v.x, v.y);
    const uint32_t hi = iq1m_pair_bits<half>(v.z, v.w);
    if (n <= 16) {
        auto *lane = dst + 4*(step*32 + pair);
        lane[2*(token/8) + high] = lo;
        lane[4 + 2*(token/8) + high] = hi;
    } else {
        auto *lane = dst + 2*((step*(n/8) + token/8)*32 + pair);
        lane[high] = lo;
        lane[2 + high] = hi;
    }
}

__device__ __forceinline__ void store(
        void *dst, pair_layout layout, float4 v, char4 q, float d, float max32,
        int n, int token, int block, int thread) {
    if (packed(layout)) {
        write_packed(static_cast<uint32_t *>(dst), layout == pair_layout::packed_xx, q, d, n, token, block, thread);
        return;
    }

    if (token >= n) {
        v = make_float4(0, 0, 0, 0);
        q = make_char4(0, 0, 0, 0);
        d = max32 = 0;
    }
    if (layout == pair_layout::iq1m_fp16) {
        write_fp16(static_cast<uint32_t *>(dst), v, n, token, block, thread);
        return;
    }
    if (layout == pair_layout::iq1m_q8) {
        if (token < n) write_q8(static_cast<block_q8_1 *>(dst), v, max32, token, block, thread);
        return;
    }
    if (layout == pair_layout::q2k) {
        const float max64 = fmaxf(max32, __shfl_xor_sync(0xffffffffu, max32, 8));
        const float inv64 = max64 > 0.0f ? 127.0f/max64 : 0.0f;
        q = quantize(v, inv64);
        d = max64 > 0.0f ? 1.0f/inv64 : 0.0f;
    }
    write_mmq(static_cast<int4 *>(dst), layout, q, d, n, token, block, thread);
}

__device__ __forceinline__ bool uses_q8_group32(pair_layout layout) {
    return packed(layout) || layout == pair_layout::d4 || layout == pair_layout::ds4;
}

static __global__ void kernel(
        const float4 *x, pair_layout a, void *out_a, pair_layout b, void *out_b, int n) {
    const int token = blockIdx.x;
    const int block = blockIdx.y;
    const int thread = threadIdx.x;
    // Muse's narrow panels use token zero for padding. The other layouts
    // use zero-filled tail tokens or skip them entirely.
    float4 v = make_float4(0, 0, 0, 0);
    if (token < n || packed(a) || packed(b)) {
        v = x[(token < n ? token : 0)*(pair_inputs/4) + 64*block + thread];
    }
    const float max32 = warp_reduce_max<8>(absolute_max(v));
    char4 q{};
    float d = 0;
    if (uses_q8_group32(a) || uses_q8_group32(b)) {
        const float inv = max32 > 0.0f ? 127.0f/max32 : 0.0f;
        q = quantize(v, inv);
        d = max32 > 0.0f ? 1.0f/inv : 0.0f;
    }
    store(out_a, a, v, q, d, max32, n, token, block, thread);
    if (b != pair_layout::invalid) {
        store(out_b, b, v, q, d, max32, n, token, block, thread);
    }
}

} // namespace pair_pack

inline bool pack_pair_activations(
        const float *x, pair_layout a, void *out_a, pair_layout b, void *out_b, int n, cudaStream_t stream) {
    if (!x || !out_a || ((uintptr_t(x) | uintptr_t(out_a) | uintptr_t(out_b)) & 15u) ||
        !pair_activation_size(a, n) || !pair_activation_size(b, n)) return false;
    if (a == b) {
        if (out_b && out_b != out_a) return false;
        b = pair_layout::invalid;
    } else if (!out_b || out_b == out_a) {
        return false;
    }
    pair_pack::kernel<<<dim3(((n+7)/8)*8, pair_inputs/256), 64, 0, stream>>>(
        reinterpret_cast<const float4 *>(x), a, out_a, b, out_b, n);
    return true;
}

} // namespace muse_38f
