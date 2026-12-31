#pragma once

#include "muse-38f.cuh"
#include "unary.cuh"

namespace muse38kn::ffn {

inline constexpr bool matching_packed_pair(int gate, int up, int tokens) {
    const auto packed = [](int kind) { return kind == 3 || kind == 5 || kind == 7; };
    return tokens >= 2 && tokens <= 16 && packed(gate) && packed(up) &&
        (tokens <= 8 || ((gate == 5) == (up == 5)));
}

template<int Panels, int Warps, bool AsyncXX>
static __device__ __forceinline__ void project(
        int kind, const uint32_t * weights, const uint32_t * activation,
        float * output, int width, int tokens, int stride, int weight_tile, int output_tile) {
    if constexpr (Warps == 1) {
        muse_38f::iq2_tile<1, Panels>(weights, activation, output, width, tokens, stride, weight_tile, output_tile);
    } else if (kind == 5) {
        muse_38f::iq2_tile<2, Panels>(weights, activation, output, width, tokens, stride, weight_tile, output_tile);
    } else if (kind == 3) {
        muse_38f::iq3_tile<3, 2, Panels>(weights, activation, output, width, tokens, stride, weight_tile, output_tile);
    } else if constexpr (AsyncXX) {
        muse38kn::iq3::project_tile<2, Panels>(weights, activation, output, width, tokens, stride, weight_tile, output_tile);
    } else {
        muse_38f::iq3_tile<7, 2, Panels>(weights, activation, output, width, tokens, stride, weight_tile, output_tile);
    }
}

// Both projections keep the reference K partition. Their outputs only
// live in CTA-local storage before applying SwiGLU and writing the result.
template<int Panels, int Warps, bool AsyncXX>
static __global__ void __launch_bounds__(64, 8) swiglu_tile(
        int gate_kind, int up_kind, const uint32_t * gate, const uint32_t * up,
        const uint32_t * gate_activation, const uint32_t * up_activation,
        float * output, int width, int tokens, int rows) {
    constexpr int row_tiles = 2 / Warps;
    constexpr int stride = row_tiles * 16;
    constexpr int values = stride * 8 * Panels;
    __shared__ __align__(16) float gate_values[values], up_values[values];

    const int output_tile = Warps == 1 ? int(threadIdx.x) / 32 : 0;
    const int tile = int(blockIdx.x) * row_tiles + output_tile;
    project<Panels, Warps, AsyncXX>(gate_kind, gate, gate_activation, gate_values, width, tokens, stride, tile, output_tile);
    __syncthreads();
    project<Panels, Warps, AsyncXX>(up_kind, up, up_activation, up_values, width, tokens, stride, tile, output_tile);
    __syncthreads();

    const int first = int(blockIdx.x) * stride;
    for (int i = threadIdx.x; i < stride * tokens; i += blockDim.x) {
        const int token = i / stride;
        const int row = i % stride;
        output[token * rows + first + row] = up_values[i] * ggml_cuda_op_silu_single(gate_values[i]);
    }
}

inline void launch_swiglu(
        int gate_kind, int up_kind, const uint32_t * gate, const uint32_t * up,
        const uint32_t * gate_activation, const uint32_t * up_activation,
        float * output, int width, int tokens, int rows, cudaStream_t stream, bool async_xx = false) {
    assert(matching_packed_pair(gate_kind, up_kind, tokens));
    assert(width > 0 && width % 256 == 0 && rows > 0 && rows % 32 == 0);
    if (async_xx && tokens <= 8) {
        swiglu_tile<1, 2, true><<<rows/16, 64, 0, stream>>>(
            gate_kind, up_kind, gate, up, gate_activation, up_activation, output, width, tokens, rows);
    } else if (tokens <= 8) {
        swiglu_tile<1, 2, false><<<rows/16, 64, 0, stream>>>(
            gate_kind, up_kind, gate, up, gate_activation, up_activation, output, width, tokens, rows);
    } else if (gate_kind == 5) {
        swiglu_tile<2, 1, false><<<rows/32, 64, 0, stream>>>(
            gate_kind, up_kind, gate, up, gate_activation, up_activation, output, width, tokens, rows);
    } else if (async_xx) {
        swiglu_tile<2, 2, true><<<rows/16, 64, 0, stream>>>(
            gate_kind, up_kind, gate, up, gate_activation, up_activation, output, width, tokens, rows);
    } else {
        swiglu_tile<2, 2, false><<<rows/16, 64, 0, stream>>>(
            gate_kind, up_kind, gate, up, gate_activation, up_activation, output, width, tokens, rows);
    }
}

} // namespace muse38kn::ffn
