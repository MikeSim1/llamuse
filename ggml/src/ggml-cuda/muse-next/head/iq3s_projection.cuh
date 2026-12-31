#pragma once

#include <cuda_fp16.h>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace muse_head {

constexpr int k_input_width = 6656;
constexpr int k_vocab_storage_rows = 202048;
constexpr int k_block_values = 256;
constexpr int k_block_bytes = 110;
constexpr int k_grid_entries = 512;
constexpr int k_blocks_per_row = k_input_width / k_block_values;
constexpr std::size_t k_row_bytes = k_blocks_per_row * k_block_bytes;
constexpr std::size_t k_tensor_bytes = k_vocab_storage_rows * k_row_bytes;
constexpr int k_max_batch = 16;
static_assert(k_blocks_per_row == 26 && k_tensor_bytes == 577857280);

// Canonical GGML IQ3_S uses little-endian half d, followed by qs[64],
// qh[8], signs[32] and scales[4]. This is distinct from GPU-packed IQ3_S.
enum : int { qs_offset = 2, qh_offset = 66, signs_offset = 74, scales_offset = 106 };

__host__ __device__ inline unsigned word_index(const std::uint8_t *block, int group, int word) {
    return unsigned(block[qs_offset + 8 * group + word]) |
        (unsigned((block[qh_offset + group] >> word) & 1) << 8);
}

__host__ __device__ inline int group_scale(const std::uint8_t *block, int group) {
    return 1 + 2 * ((block[scales_offset + group / 2] >> (4 * (group % 2))) & 15);
}

inline float half_to_float(std::uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int mantissa = bits & 1023;
    const float magnitude = exponent == 31
        ? (mantissa == 0 ? std::numeric_limits<float>::infinity() :
                           std::numeric_limits<float>::quiet_NaN())
        : std::ldexp(float(mantissa + (exponent == 0 ? 0 : 1024)),
                     std::max(1, exponent) - 25);
    return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

inline void decode_cpu(const std::uint8_t *row, const std::uint32_t *grid, float *result) {
    for (int block_index = 0; block_index < k_blocks_per_row; ++block_index) {
        const std::uint8_t *block = row + block_index * k_block_bytes;
        const float d = half_to_float(std::uint16_t(block[0] | (unsigned(block[1]) << 8)));
        for (int group = 0; group < 8; ++group) {
            const float scale = d * float(group_scale(block, group));
            for (int word = 0; word < 8; ++word) {
                const unsigned values = grid[word_index(block, group, word)];
                const unsigned signs = block[signs_offset + 4 * group + word / 2]
                    >> (4 * (word % 2));
                for (int i = 0; i < 4; ++i) {
                    const float mag = float((values >> (8 * i)) & 255);
                    result[block_index * 256 + group * 32 + word * 4 + i] =
                        scale * ((signs & (1u << i)) ? -mag : mag);
                }
            }
        }
    }
}

// Adapt a GGML row decoder to this signature. Returning false disables use.
using reference_decoder = bool (*)(const std::uint8_t *canonical, float *result, int values);

inline bool validate_layout(const std::uint8_t *weights, const std::uint32_t *grid,
                            int split_row, reference_decoder reference) {
    if (!weights || !grid || !reference || split_row < 1 || split_row >= k_vocab_storage_rows) {
        return false;
    }
    std::array<float, k_input_width> expected;
    std::array<float, k_input_width> actual;
    const int probes[] = {0, 1, 1777, 34021, k_vocab_storage_rows / 2,
                          split_row - 1, split_row, k_vocab_storage_rows - 1};
    for (const int row_index : probes) {
        const std::uint8_t *row = weights + std::size_t(row_index) * k_row_bytes;
        expected.fill(std::numeric_limits<float>::quiet_NaN());
        if (!reference(row, expected.data(), k_input_width)) {
            return false;
        }
        decode_cpu(row, grid, actual.data());
        for (int i = 0; i < k_input_width; ++i) {
            // All canonical values here are integer multiples of a binary16
            // scale. This sequence is exactly representable in float.
            if (!std::isfinite(actual[i]) || expected[i] != actual[i]) {
                return false;
            }
        }
    }
    return true;
}

namespace detail {

// Each warp owns a row and shares each decoded weight across Tokens inputs.
// Each lane owns eight consecutive values in each 256-value block.
// The same operation order works on SM 75 and SM 86.
template<int Tokens>
__global__ void project(const std::uint8_t *__restrict__ weights, int rows,
                        const std::uint32_t *__restrict__ grid,
                        const float *__restrict__ activation, float *__restrict__ logits,
                        std::size_t logit_pitch) {
    __shared__ std::uint32_t codebook[k_grid_entries];
    for (int i = int(threadIdx.x); i < k_grid_entries; i += int(blockDim.x)) {
        codebook[i] = grid[i];
    }
    __syncthreads();

    constexpr int warps = 4;
    const int row = int(blockIdx.x) * warps + int(threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    const int lane = int(threadIdx.x) % 32;
    const std::uint8_t *base = weights + std::size_t(row) * k_row_bytes;
    float sums[Tokens] = {};
    for (int b = 0; b < k_blocks_per_row; ++b) {
        const std::uint8_t *block = base + b * k_block_bytes;
        __half_raw d;
        d.x = static_cast<unsigned short>(block[0] | (unsigned(block[1]) << 8));
        const int group = lane / 4;
        const int word = 2 * (lane % 4);
        const float scale = __half2float(__half(d)) * float(group_scale(block, group));
        const unsigned signs = block[signs_offset + lane];
        const unsigned lower = codebook[word_index(block, group, word)];
        const unsigned upper = codebook[word_index(block, group, word + 1)];
        const int activation_base = b * k_block_values + 8 * lane;
        #pragma unroll
        for (int value = 0; value < 8; ++value) {
            const unsigned packed = value < 4 ? lower : upper;
            const float magnitude = float((packed >> ((value & 3) * 8)) & 255);
            const float weight = scale * ((signs & (1u << value)) ? -magnitude : magnitude);
            #pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                sums[token] = fmaf(weight, activation[token * k_input_width + activation_base + value],
                                   sums[token]);
            }
        }
    }
    #pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        float result = sums[token];
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            result += __shfl_down_sync(0xffffffffu, result, offset);
        }
        if (!lane) {
            logits[std::size_t(token) * logit_pitch + row] = result;
        }
    }
}

template<int Tokens>
inline cudaError_t launch_typed(const std::uint8_t *weights, int rows,
                                const std::uint32_t *grid, const float *activation,
                                float *logits, std::size_t pitch, cudaStream_t stream) {
    project<Tokens><<<(rows + 3) / 4, 128, 0, stream>>>(weights, rows, grid, activation, logits, pitch);
    return cudaPeekAtLastError();
}
} // namespace detail

// Each activation column is contiguous in K. Each output column holds contiguous
// vocabulary rows and may have a caller-supplied stride for scattered output.
inline cudaError_t launch(const std::uint8_t *weights, int rows, const std::uint32_t *grid,
                          const float *activation, int tokens, float *logits,
                          std::size_t pitch_elements, cudaStream_t stream) {
    if (!weights || !grid || !activation || !logits || rows < 1 || rows > k_vocab_storage_rows ||
        pitch_elements < std::size_t(rows) || tokens < 1 || tokens > k_max_batch) {
        return cudaErrorInvalidValue;
    }
    // Keep weights shared across the usual complete verification widths.
    int offset = 0;
    while (offset < tokens) {
        const float *input = activation + offset * k_input_width;
        float *output = logits + std::size_t(offset) * pitch_elements;
        const int remaining = tokens - offset;
        const int n = remaining >= 16 ? 16 : remaining >= 8 ? 8 :
                      remaining >= 4 ? 4 : remaining >= 2 ? 2 : 1;
        cudaError_t status;
        switch (n) {
            case 1: status = detail::launch_typed<1>(weights, rows, grid, input, output, pitch_elements, stream); break;
            case 2: status = detail::launch_typed<2>(weights, rows, grid, input, output, pitch_elements, stream); break;
            case 4: status = detail::launch_typed<4>(weights, rows, grid, input, output, pitch_elements, stream); break;
            case 8: status = detail::launch_typed<8>(weights, rows, grid, input, output, pitch_elements, stream); break;
            default: status = detail::launch_typed<16>(weights, rows, grid, input, output, pitch_elements, stream); break;
        }
        if (status != cudaSuccess) {
            return status;
        }
        offset += n;
    }
    return cudaSuccess;
}

} // namespace muse_head
