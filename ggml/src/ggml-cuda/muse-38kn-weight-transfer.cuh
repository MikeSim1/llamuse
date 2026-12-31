#pragma once

#include "muse-38kn-weight.cuh"

namespace muse38kn_weight {

static void transfer(ggml_tensor const * w, void * bytes, size_t offset, size_t size,
                     cudaStream_t stream, bool upload) {
    const auto map = tensor_layout(w);
    GGML_ASSERT(live(w) && map.valid() && offset <= map.bytes() && size <= map.bytes() - offset);
    if (!size) {
        return;
    }
    auto * device = static_cast<uint8_t *>(w->data);
    auto * host = static_cast<uint8_t *>(bytes);
    if (offset == 0 && size == map.bytes()) {
        std::vector<uint32_t> packed(size/sizeof(uint32_t));
        if (upload) {
            GGML_ASSERT(pack(map, host, packed.data(), size));
            CUDA_CHECK(cudaMemcpyAsync(device, packed.data(), size, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(packed.data(), device, size, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            GGML_ASSERT(unpack_host(map, packed.data(), host, size));
        }
        return;
    }

    // Unusual partial transfers preserve the order of the logical ggml tensor.
    const auto row_bytes = size_t(map.units)*map.unit_bytes;
    size_t cursor = offset;
    const auto end = offset + size;
    while (cursor < end) {
        const int row = int(cursor/row_bytes);
        const int strip = int((cursor%row_bytes)/map.strip_bytes);
        const size_t within = (cursor%row_bytes)%map.strip_bytes;
        const size_t count = std::min(end - cursor, map.strip_bytes - within);
        auto * p = device + map.packed_strip(row, strip) + within;
        auto * q = host + cursor - offset;
        if (upload) {
            CUDA_CHECK(cudaMemcpyAsync(p, q, count, cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(q, p, count, cudaMemcpyDeviceToHost, stream));
        }
        cursor += count;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

static __global__ void unpack_kernel(const uint32_t * __restrict__ packed,
                                     uint32_t * __restrict__ canonical, layout map) {
    const size_t index = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (index >= map.bytes()/sizeof(uint32_t)) {
        return;
    }
    const size_t row_bytes = size_t(map.units)*map.unit_bytes;
    const auto byte = index * sizeof(uint32_t);
    const int row = int(byte/row_bytes);
    const int strip = int((byte%row_bytes)/map.strip_bytes);
    const auto offset = map.packed_strip(row, strip) + (byte%row_bytes)%map.strip_bytes;
    canonical[index] = packed[offset/sizeof(uint32_t)];
}

static void unpack(const ggml_tensor * w, uint32_t * output, cudaStream_t stream) {
    const auto map = tensor_layout(w);
    GGML_ASSERT(live(w) && map.valid() && !(map.strip_bytes & 3));
    constexpr unsigned threads = 256;
    const unsigned grid = unsigned((map.bytes()/sizeof(uint32_t) + threads - 1)/threads);
    unpack_kernel<<<grid, threads, 0, stream>>>(static_cast<const uint32_t *>(w->data), output, map);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace muse38kn_weight
