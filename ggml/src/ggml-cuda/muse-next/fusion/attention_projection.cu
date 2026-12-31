#include "attention_projection.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <limits>

namespace muse_iq2 {
namespace {

constexpr int warp_width = 32;
constexpr int attention_tile = 4;
constexpr int projection_tile = 4;
using byte = unsigned char;

__device__ float half_at(const byte * p) {
    const auto bits = static_cast<unsigned short>(p[0] | (unsigned(p[1]) << 8));
    return __half2float(__ushort_as_half(bits));
}

__device__ int signed_byte(byte b) {
    return b < 128 ? int(b) : int(b) - 256;
}

__device__ float cache_at(const byte * row, int component, cache_format type) {
    if (type == cache_format::f32) {
        return reinterpret_cast<const float *>(row)[component];
    }
    if (type == cache_format::f16) return half_at(row + 2 * component);
    const byte * block = row + (component / 32) * q8_0_block_bytes;
    return half_at(block) * signed_byte(block[2 + component % 32]);
}

__device__ const byte * cache_row(const cache_view & view, int position, int head) {
    return static_cast<const byte *>(view.data) + std::size_t(position) * view.position_stride
           + std::size_t(head) * view.head_stride;
}

__device__ float sum_warp(float value) {
    for (int d = 16; d; d /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, d);
    }
    return value;
}

__device__ float gated(float value, float logit) {
    return value * (1.0f / (1.0f + expf(-logit)));
}

template<int QueryWidth, int ValueWidth>
__global__ void attention_kernel(attention_args a) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int kvh = h / (a.query_heads / a.kv_heads);
    const int lane = threadIdx.x % warp_width;
    const int slot = threadIdx.x / warp_width;
    const float * query = a.query + std::size_t(qi) * a.query_stride + std::size_t(h) * a.query_head_stride;
    const float * mask = a.mask ? a.mask + std::size_t(qi) * a.mask_stride + std::size_t(h) * a.mask_head_stride : nullptr;
    const float * gate = a.gate ? a.gate + std::size_t(qi) * a.gate_stride + std::size_t(h) * a.gate_head_stride : nullptr;
    __shared__ float scores[attention_tile];
    __shared__ float probability[attention_tile];
    __shared__ float old_weight;
    __shared__ float normalizer;
    __shared__ float result[ValueWidth];
    float running_max = -CUDART_INF_F;
    float numerator = 0.0f;
    float q[QueryWidth / warp_width];

    #pragma unroll
    for (int i = 0; i < QueryWidth / warp_width; ++i) {
        q[i] = query[i * warp_width + lane];
    }
    if (threadIdx.x == 0) {
        normalizer = 0.0f;
    }

    for (int base = 0; base < a.positions; base += attention_tile) {
        const int pos = base + slot;
        const float bias = pos >= a.positions ? -CUDART_INF_F :
            (mask ? mask[pos] : a.mask_f16 ? __half2float(__ushort_as_half(
                a.mask_f16[std::size_t(qi)*a.mask_stride + std::size_t(h)*a.mask_head_stride + pos])) : 0.0f);
        float score = -CUDART_INF_F;
        if (bias != -CUDART_INF_F) {
            const byte * k = cache_row(a.key, pos, kvh);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < QueryWidth / warp_width; ++i) {
                dot = fmaf(q[i], cache_at(k, i * warp_width + lane, a.key.format), dot);
            }
            score = sum_warp(dot) * a.scale;
            if (a.softcap > 0.0f) {
                score = a.softcap * tanhf(score / a.softcap);
            }
            score += bias;
        }
        if (lane == 0) {
            scores[slot] = score;
        }
        // A single barrier covers both the new scores and completion of
        // the previous tile's reads from the separate probability array.
        __syncthreads();

        if (threadIdx.x == 0) {
            float max_score = running_max;
            #pragma unroll
            for (int i = 0; i < attention_tile; ++i) {
                max_score = fmaxf(max_score, scores[i]);
            }
            old_weight = running_max == -CUDART_INF_F ? 0.0f : expf(running_max - max_score);
            normalizer *= old_weight;
            #pragma unroll
            for (int i = 0; i < attention_tile; ++i) {
                probability[i] = scores[i] == -CUDART_INF_F ? 0.0f : expf(scores[i] - max_score);
                normalizer += probability[i];
            }
            running_max = max_score;
        }
        __syncthreads();

        if (threadIdx.x < ValueWidth) {
            numerator *= old_weight;
            #pragma unroll
            for (int i = 0; i < attention_tile; ++i) {
                if (probability[i] != 0.0f) {
                    const byte * v = cache_row(a.value, base + i, kvh);
                    numerator = fmaf(probability[i], cache_at(v, threadIdx.x, a.value.format), numerator);
                }
            }
        }
    }

    const int component = threadIdx.x;
    if (component < ValueWidth) {
        result[component] = normalizer > 0.0f ? numerator / normalizer : 0.0f;
    }
    __syncthreads();
    if (component < ValueWidth) {
        float attended = result[component];
        if (a.value_transform) {
            const float * matrix_row = a.value_transform + std::size_t(h) * a.transform_head_stride
                                       + std::size_t(component) * ValueWidth;
            attended = 0.0f;
            for (int c = 0; c < ValueWidth; ++c) {
                attended = fmaf(matrix_row[c], result[c], attended);
            }
        }
        float * out = a.output + std::size_t(qi) * a.output_stride + std::size_t(h) * a.output_head_stride;
        out[component] = gate ? gated(attended, gate[component]) : attended;
    }
}

__global__ void gate_pack_kernel(gate_pack_args a) {
    const int row = blockIdx.y;
    const int column = blockIdx.x * warp_width + threadIdx.x;
    const float v = gated(a.attention[std::size_t(row) * a.attention_stride + column],
                          a.gate[std::size_t(row) * a.gate_stride + column]);
    if (a.output_f32) {
        a.output_f32[std::size_t(row) * a.output_stride + column] = v;
    }
    if (!a.output_q8_0) {
        return;
    }
    float max_abs = fabsf(v);
    for (int i = 16; i; i /= 2) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, i));
    }
    const float d = max_abs / 127.0f;
    const float inv_d = d == 0.0f ? 0.0f : 1.0f / d;
    const int quant = max(-127, min(127, int(roundf(v * inv_d))));
    byte * out = static_cast<byte *>(a.output_q8_0) + std::size_t(row) * a.packed_stride
                 + std::size_t(blockIdx.x) * q8_0_block_bytes;
    if (threadIdx.x == 0) {
        const unsigned short bits = __half_as_ushort(__float2half_rn(d));
        out[0] = byte(bits);
        out[1] = byte(bits >> 8);
    }
    out[2 + threadIdx.x] = byte(quant);
}

__device__ void q4k_scale(const byte * packed, int group, int & scale, int & minimum) {
    if (group < 4) {
        scale = packed[group] & 63;
        minimum = packed[group + 4] & 63;
    } else {
        scale = (packed[group + 4] & 15) | ((packed[group - 4] >> 6) << 4);
        minimum = (packed[group + 4] >> 4) | ((packed[group] >> 6) << 4);
    }
}

__device__ int pack_signed_bytes(const byte * p) {
    return static_cast<int>(unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16)
                            | (unsigned(p[3]) << 24));
}

__device__ int dot4(int w, const byte * q) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(w, pack_signed_bytes(q), 0);
    #else
    int result = 0;
    for (int i = 0; i < 4; ++i) {
        result += ((w >> (i * 8)) & 15) * signed_byte(q[i]);
    }
    return result;
    #endif
}

template<bool Packed>
__global__ void q4k_projection_kernel(q4k_projection_args a) {
    const int channel = blockIdx.x;
    const int row_base = blockIdx.y * projection_tile;
    const int lane = threadIdx.x;
    const int group = lane / 4;
    const int start = (lane % 4) * 8;
    const int shift = (group % 2) * 4;
    float dot[projection_tile] = {};
    const byte * wrow = static_cast<const byte *>(a.weights) + std::size_t(channel) * a.weight_stride;
    for (int block = 0; block < a.input_width / 256; ++block) {
        const byte * w = wrow + std::size_t(block) * q4_k_block_bytes;
        int scale, min;
        q4k_scale(w + 4, group, scale, min);
        const float d = half_at(w) * scale;
        const float m = half_at(w + 2) * min;
        const byte * wq = w + 16 + (group / 2) * 32 + start;
        int codes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            codes[i] = (wq[i] >> shift) & 15;
        }
        int lo = 0, hi = 0;
        if constexpr (Packed) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                lo |= codes[i] << (i * 8);
                hi |= codes[4 + i] << (i * 8);
            }
        }
        #pragma unroll
        for (int tok = 0; tok < projection_tile; ++tok) {
            const int row = row_base + tok;
            if (row >= a.rows) {
                break;
            }
            const byte * xrow = static_cast<const byte *>(a.activations) + std::size_t(row) * a.activation_stride;
            if constexpr (Packed) {
                const byte * x = xrow + (std::size_t(block) * 8 + group) * q8_0_block_bytes;
                const byte * xq = x + 2 + start;
                int sum = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum += signed_byte(xq[i]);
                }
                const int code_dot = dot4(lo, xq) + dot4(hi, xq + 4);
                dot[tok] += (d * code_dot - m * sum) * half_at(x);
            } else {
                const float * x = reinterpret_cast<const float *>(xrow) +
                                  std::size_t(block) * 256 + group * 32 + start;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot[tok] = fmaf((d * codes[i] - m), x[i], dot[tok]);
                }
            }
        }
    }
    #pragma unroll
    for (int tok = 0; tok < projection_tile; ++tok) {
        const float reduced = sum_warp(dot[tok]);
        if (lane == 0 && row_base + tok < a.rows) {
            a.output[std::size_t(row_base + tok) * a.output_stride + channel] = reduced;
        }
    }
}

bool row_extent(std::size_t n, std::size_t stride, std::size_t width, std::size_t & span) {
    if (!n || stride < width ||
        (n - 1 && stride > (std::numeric_limits<std::size_t>::max() - width) / (n - 1))) {
        return false;
    }
    span = (n - 1) * stride + width;
    return true;
}

bool valid_heads(int tokens, int heads, int dim, std::size_t outer, std::size_t inner) {
    std::size_t each, total;
    return ((row_extent(heads, inner, dim, each) && row_extent(tokens, outer, each, total)) ||
            (row_extent(tokens, outer, dim, each) && row_extent(heads, inner, each, total)))
           && total <= std::numeric_limits<std::size_t>::max() / sizeof(float);
}

bool valid_rows(int rows, std::size_t stride, std::size_t width, std::size_t element_size = 1) {
    std::size_t span;
    return row_extent(rows, stride, width, span) &&
           span <= std::numeric_limits<std::size_t>::max() / element_size;
}

bool valid_cache(const cache_view & v, int positions, int heads, int dim) {
    if (!v.data || (v.format != cache_format::f32 && v.format != cache_format::q8_0 &&
                    v.format != cache_format::f16)) {
        return false;
    }
    std::size_t span;
    const auto width = v.format == cache_format::q8_0 ? (dim / 32) * q8_0_block_bytes :
        dim * (v.format == cache_format::f16 ? 2u : sizeof(float));
    if (v.format == cache_format::f32 &&
        ((reinterpret_cast<std::uintptr_t>(v.data) | v.head_stride | v.position_stride) % alignof(float))) {
        return false;
    }
    return (row_extent(heads, v.head_stride, width, span) && valid_rows(positions, v.position_stride, span)) ||
           (row_extent(positions, v.position_stride, width, span) && valid_rows(heads, v.head_stride, span));
}

}

bool supports_attention(const attention_args & a) {
    const auto supported = [](int v) { return v == 64 || v == 128; };
    if (!a.query || !a.output || a.queries < 1 || a.positions < 1 ||
        a.positions > std::numeric_limits<int>::max() - attention_tile ||
        a.query_heads < 1 || a.query_heads > 65535 || a.kv_heads < 1 ||
        a.query_heads % a.kv_heads || !supported(a.query_width) || !supported(a.value_width) ||
        !std::isfinite(a.scale) || !std::isfinite(a.softcap) || a.softcap < 0.0f) {
        return false;
    }
    if (!valid_cache(a.key, a.positions, a.kv_heads, a.query_width) ||
        !valid_cache(a.value, a.positions, a.kv_heads, a.value_width) ||
        !valid_heads(a.queries, a.query_heads, a.query_width, a.query_stride, a.query_head_stride) ||
        !valid_heads(a.queries, a.query_heads, a.value_width, a.output_stride, a.output_head_stride) ||
        (a.gate && !valid_heads(a.queries, a.query_heads, a.value_width, a.gate_stride, a.gate_head_stride)) ||
        (a.mask && a.mask_f16) ||
        ((a.mask || a.mask_f16) && !valid_heads(a.queries, a.mask_head_stride ? a.query_heads : 1, a.positions,
                                a.mask_stride, a.mask_head_stride ? a.mask_head_stride : a.positions)) ||
        (a.value_transform && a.transform_head_stride &&
         !valid_rows(a.query_heads, a.transform_head_stride, a.value_width * a.value_width, sizeof(float)))) {
        return false;
    }
    return true;
}

cudaError_t launch_attention(const attention_args & a, cudaStream_t stream) {
    if (!supports_attention(a)) return cudaErrorInvalidValue;
    dim3 grid(a.queries, a.query_heads);
    if (a.query_width == 128) {
        if (a.value_width == 128) {
            attention_kernel<128, 128><<<grid, 128, 0, stream>>>(a);
        } else {
            attention_kernel<128, 64><<<grid, 128, 0, stream>>>(a);
        }
    } else if (a.value_width == 128) {
        attention_kernel<64, 128><<<grid, 128, 0, stream>>>(a);
    } else {
        attention_kernel<64, 64><<<grid, 128, 0, stream>>>(a);
    }
    return cudaGetLastError();
}

cudaError_t launch_gate_pack(const gate_pack_args & a, cudaStream_t stream) {
    if (!a.attention || !a.gate || (!a.output_f32 && !a.output_q8_0) ||
        a.rows < 1 || a.rows > 65535 || a.columns < 32 || a.columns % 32 ||
        !valid_rows(a.rows, a.attention_stride, a.columns, sizeof(float)) ||
        !valid_rows(a.rows, a.gate_stride, a.columns, sizeof(float)) ||
        (a.output_f32 && !valid_rows(a.rows, a.output_stride, a.columns, sizeof(float))) ||
        (a.output_q8_0 && !valid_rows(a.rows, a.packed_stride, (a.columns / 32) * q8_0_block_bytes))) {
        return cudaErrorInvalidValue;
    }
    gate_pack_kernel<<<dim3(a.columns / 32, a.rows), 32, 0, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_q4k_project(const q4k_projection_args & a, cudaStream_t stream) {
    if (!a.weights || !a.activations || !a.output || a.rows < 1 || a.rows > 65535 * projection_tile ||
        a.input_width < 256 || a.input_width % 256 || a.output_width < 1 ||
        (a.activation_format != cache_format::f32 && a.activation_format != cache_format::q8_0)) {
        return cudaErrorInvalidValue;
    }
    const bool packed = a.activation_format == cache_format::q8_0;
    const auto bytes = packed ? (a.input_width / 32) * q8_0_block_bytes : a.input_width * sizeof(float);
    if ((!packed && ((reinterpret_cast<std::uintptr_t>(a.activations) | a.activation_stride) % alignof(float))) ||
        !valid_rows(a.rows, a.activation_stride, bytes) ||
        !valid_rows(a.output_width, a.weight_stride, (a.input_width / 256) * q4_k_block_bytes) ||
        !valid_rows(a.rows, a.output_stride, a.output_width, sizeof(float))) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(a.output_width, (a.rows + projection_tile - 1) / projection_tile);
    if (packed) {
        q4k_projection_kernel<true><<<grid, warp_width, 0, stream>>>(a);
    } else {
        q4k_projection_kernel<false><<<grid, warp_width, 0, stream>>>(a);
    }
    return cudaGetLastError();
}
}
