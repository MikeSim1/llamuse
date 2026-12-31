#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace muse_iq2 {

enum class cache_format { f32, q8_0, f16 };

// Each key/value position consists of kv_heads rows. Strides are in bytes.
struct cache_view {
    const void * data = nullptr;
    std::size_t position_stride = 0;
    std::size_t head_stride = 0;
    cache_format format = cache_format::f32;
};

struct attention_args {
    const float * query = nullptr;
    cache_view key, value;
    const float * mask = nullptr;
    const float * gate = nullptr;
    const float * value_transform = nullptr;
    float * output = nullptr;
    int queries = 0, positions = 0, query_heads = 0, kv_heads = 0;
    int query_width = 0, value_width = 0;
    std::size_t query_stride = 0, query_head_stride = 0;
    std::size_t output_stride = 0, output_head_stride = 0;
    std::size_t gate_stride = 0, gate_head_stride = 0;
    std::size_t mask_stride = 0, mask_head_stride = 0;
    std::size_t transform_head_stride = 0;
    float scale = 1.0f;
    float softcap = 0.0f;
    // GGML flash attention normally carries an additive FP16 mask. Its
    // strides use half elements. Only one of mask and mask_f16 may be set.
    const std::uint16_t * mask_f16 = nullptr;
};

// All FP32 strides use element counts. Mask entries are finite biases or -inf.
// A zero mask_head_stride uses the same mask across heads. A null mask means
// all positions are visible. A non-null transform is a row-major value_width
// square matrix, optionally selected by query head, applied before gating.
bool supports_attention(const attention_args & args);
cudaError_t launch_attention(const attention_args & args, cudaStream_t stream);

struct gate_pack_args {
    const float * attention = nullptr;
    const float * gate = nullptr;
    float * output_f32 = nullptr;
    void * output_q8_0 = nullptr;
    int rows = 0, columns = 0;
    std::size_t attention_stride = 0, gate_stride = 0, output_stride = 0;
    std::size_t packed_stride = 0;
};

// At least one output is required. Packed rows use canonical GGML Q8_0
// groups. FP32 rows use float element strides. Packed rows use byte strides.
cudaError_t launch_gate_pack(const gate_pack_args & args, cudaStream_t stream);

struct q4k_projection_args {
    const void * weights = nullptr;
    const void * activations = nullptr;
    float * output = nullptr;
    int rows = 0, input_width = 0, output_width = 0;
    std::size_t weight_stride = 0, activation_stride = 0, output_stride = 0;
    cache_format activation_format = cache_format::f32;
};

// Weights are canonical GGML Q4_K. Weight and activation strides are in
// bytes. Output stride is in float elements. No bias is applied.
cudaError_t launch_q4k_project(const q4k_projection_args & args, cudaStream_t stream);

inline constexpr std::size_t q8_0_block_bytes = 34;
inline constexpr std::size_t q4_k_block_bytes = 144;

}
