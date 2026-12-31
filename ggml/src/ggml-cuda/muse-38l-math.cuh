#pragma once

#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"

namespace muse38l {

bool math_supported(ggml_type type, int batch);
bool math_compatible(const ggml_tensor & weight, int batch);

// Weights and activations are on ctx.device. The weight descriptor uses canonical GGUF blocks.
// Activations and output are separate contiguous F32 matrices with one column per token.
void matmul(ggml_backend_cuda_context & ctx, const ggml_tensor & weight,
            const float * input, float * output, int batch);
void swiglu(cudaStream_t stream, float * gate, const float * up, int count);

} // namespace muse38l
