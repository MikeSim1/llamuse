#pragma once

#include "iq2_pack.hpp"
#include <cuda_fp16.h>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif
#include <cmath>

namespace muse_iq2_pack {

struct DeviceView {
    const uint32_t *offsets;
    const uint32_t *payload;
    Layout layout;
    unsigned rows;
    unsigned blocks_per_row;
    unsigned tiles_per_row;
};

inline DeviceView device_view(const PackedMatrix &matrix, const uint32_t *device_offsets,
                              const uint32_t *device_payload) {
    return {device_offsets, device_payload, matrix.layout,
            matrix.rows, matrix.blocks_per_row, matrix.tiles_per_row};
}

__device__ __forceinline__ unsigned valid_blocks(DeviceView view, unsigned tile) {
    const unsigned remaining = view.blocks_per_row - tile * tile_blocks;
    return remaining < tile_blocks ? remaining : tile_blocks;
}

// A full CTA calls this function with matching row and tile. The caller
// synchronizes after any use of dest before decoding into it again.
template<unsigned Threads>
__device__ void decode_tile(DeviceView view, unsigned row, unsigned tile, uint8_t *dest) {
    const auto address = std::size_t(row) * view.tiles_per_row + tile;
    const uint8_t *packet = reinterpret_cast<const uint8_t *>(view.payload + view.offsets[address]);
    const unsigned count = valid_blocks(view, tile);
    const unsigned pitch = (count + 3) & ~3u;
    const unsigned header = (2 * view.layout.sparse + 3) & ~3u;
    // One warp shares a plane's descriptor and bitmap. Padded lanes do no
    // loads, and the fixed tile width removes dynamic division.
    for (unsigned i = threadIdx.x; i < tile_blocks * block_bytes; i += Threads) {
        const unsigned plane = i / tile_blocks;
        const unsigned block = i % tile_blocks;
        if (block >= count) continue;
        const unsigned index = view.layout.index[plane];
        uint8_t value;
        if (index < sparse_flag) {
            value = packet[header + index * pitch + block];
        } else {
            const unsigned position = 2 * (index - sparse_flag);
            const unsigned offset = unsigned(packet[position]) | (unsigned(packet[position + 1]) << 8);
            // Sparse field starts are multiples of four within the payload.
            const uint32_t bitmap = *reinterpret_cast<const uint32_t *>(packet + offset);
            const uint32_t bit = uint32_t(1) << block;
            value = (bitmap & bit) ? packet[offset + 4 + __popc(bitmap & (bit - 1))] : view.layout.fill[plane];
        }
        dest[block_bytes * block + plane] = value;
    }
    __syncthreads();
}

// The little-endian IQ2_S grid from GGML contains 1024 entries of eight
// unsigned byte magnitudes each. Supply it in device-visible memory.
struct IQ2SDequantizer {
    const uint64_t *grid;

    __device__ __forceinline__ float operator()(const uint8_t *block, unsigned i) const {
        constexpr unsigned q_low = 2;
        constexpr unsigned signs = 34;
        constexpr unsigned q_high = 66;
        constexpr unsigned scales = 74;
        static_assert(scales + 8 == block_bytes, "canonical IQ2_S offsets changed");
        const unsigned group = i >> 5;
        const unsigned subgroup = (i >> 3) & 3;
        const unsigned code_offset = 4 * group + subgroup;
        const unsigned code_high = (unsigned(block[q_high + group]) >> (2 * subgroup)) & 3;
        const unsigned code = unsigned(block[q_low + code_offset]) | (code_high << 8);
        const unsigned bit = i & 7;
        const uint8_t magnitude = uint8_t(grid[code] >> (8 * bit));
        const auto sign = (block[signs + code_offset] >> bit) & 1;
        const unsigned scale = (unsigned(block[scales + group]) >> (4 * (subgroup >> 1))) & 15;
        const uint16_t half_bits = uint16_t(block[0]) | (uint16_t(block[1]) << 8);
        const float d = __half2float(__ushort_as_half(half_bits));
        return (d * (0.5f + float(scale)) * 0.25f) * (sign ? -float(magnitude) : float(magnitude));
    }
};

template<unsigned Batch, unsigned Threads, class Dequantizer>
__global__ void packed_projection(DeviceView view, const float *activations, std::size_t input_stride,
                                  float *output, std::size_t output_stride, Dequantizer dequantize) {
    static_assert(Threads >= 32 && Threads <= 256 && Threads % 32 == 0, "use whole warps");
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    constexpr unsigned warps = Threads / 32;
    __shared__ uint8_t canonical[tile_blocks * block_bytes];
    __shared__ float reduced[Batch][warps];
    float sums[Batch]{};
    for (unsigned tile = 0; tile < view.tiles_per_row; ++tile) {
        decode_tile<Threads>(view, row, tile, canonical);
        const std::size_t base = std::size_t(tile) * tile_blocks * block_elements;
        const unsigned count = valid_blocks(view, tile) * block_elements;
        for (unsigned i = threadIdx.x; i < count; i += Threads) {
            const float weight = dequantize(canonical + block_bytes * (i / block_elements), i % block_elements);
            #pragma unroll
            for (unsigned b = 0; b < Batch; ++b)
                sums[b] = fmaf(weight, activations[b * input_stride + base + i], sums[b]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned b = 0; b < Batch; ++b) {
        for (unsigned stride = 16; stride != 0; stride >>= 1)
            sums[b] += __shfl_down_sync(0xffffffffu, sums[b], stride);
        if (lane == 0) reduced[b][warp] = sums[b];
    }
    __syncthreads();
    if (threadIdx.x < Batch) {
        float sum = 0;
        for (unsigned w = 0; w < warps; ++w) sum += reduced[threadIdx.x][w];
        output[threadIdx.x * output_stride + row] = sum;
    }
}

// The caller owns the stream and its trust boundary. Pass a DeviceView from
// a validated pack(), with offsets, payload, grid, activations and output
// accessible on the stream's device. Activations and output are column-major.
template<unsigned Batch, class Dequantizer>
inline cudaError_t launch_projection(DeviceView view, const float *activations, std::size_t input_stride,
                                     float *output, std::size_t output_stride, Dequantizer dequantize,
                                     cudaStream_t stream) {
    static_assert(Batch >= 1 && Batch <= 8, "verification expects at most eight token columns");
    if (!view.rows || view.rows > 2147483647u || !view.blocks_per_row ||
        !view.offsets || !view.payload || !activations || !output ||
        view.layout.sparse == 0 || view.layout.sparse + view.layout.dense != block_bytes ||
        view.tiles_per_row != 1 + (view.blocks_per_row - 1) / tile_blocks ||
        input_stride < std::size_t(view.blocks_per_row) * block_elements ||
        output_stride < view.rows) {
        return cudaErrorInvalidValue;
    }
    packed_projection<Batch, 128><<<view.rows, 128, 0, stream>>>(
        view, activations, input_stride, output, output_stride, dequantize);
    return cudaPeekAtLastError();
}

} // namespace muse_iq2_pack
