#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

#include <cstddef>

namespace muse38l {

// n is a positive multiple of 256. The base addresses are 16-byte aligned.
// Each mapped address is the stream device's alias of the same pinned allocation.
// Record a producer event after send, then wait on it before receive on the consumer.
// Record a consumer event before the producer reuses the wire allocation.
constexpr int link_block = 256;
std::size_t wire_bytes(int n, bool quant);
cudaError_t send(cudaStream_t stream, const float * src, void * mapped, int n, bool quant, bool persist);
cudaError_t receive(cudaStream_t stream, const void * mapped, float * dst, int n, bool quant, bool persist, bool add);

} // namespace muse38l

