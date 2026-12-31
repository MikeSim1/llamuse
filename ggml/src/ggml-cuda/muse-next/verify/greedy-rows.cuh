#pragma once
#include "muse-38kn-greedy.h"

// Include after burst-backend.cuh. All launches are ordered on the same stream
// as the target. No synchronization or host decision between graph stages.
#ifdef MUSE_38KN_BURST_GRAPH
namespace muse38kn_burst {
constexpr size_t greedy_stride = size_t(muse_verify::vocabulary) * sizeof(float);
static_assert(muse_verify::vocabulary == muse38kn_rounds::vocabulary);

inline void release_greedy(greedy_rows & cache) {
    ggml_cuda_set_device(0);
    if (cache.device) CUDA_CHECK(cudaFree(cache.device));
    if (cache.host) CUDA_CHECK(cudaFreeHost(cache.host));
    cache = {};
}

inline void restore_greedy(greedy_rows & cache, float * target, int requested) {
    if (!cache.live || requested >= cache.capacity) return;
    const uint64_t wanted = requested < 0 ? cache.live : cache.live & (UINT64_C(1) << requested);
    if (!wanted) return;
    GGML_ASSERT(target && cache.device && width_ok(cache.capacity));
    ggml_cuda_set_device(0);
    auto stream = static_cast<cudaStream_t>(cache.stream);
    const auto * src = static_cast<const char *>(cache.device);
    auto * dst = reinterpret_cast<char *>(target);
    for (int i = 0; i < cache.capacity;) {
        if (!(wanted & (UINT64_C(1) << i))) { ++i; continue; }
        const int begin = i++;
        while (i < cache.capacity && (wanted & (UINT64_C(1) << i))) ++i;
        CUDA_CHECK(cudaMemcpyAsync(dst + begin*greedy_stride, src + begin*greedy_stride,
                   (i - begin)*greedy_stride, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cache.live &= ~wanted;
}

inline bool reserve_greedy(greedy_rows & cache, int total, cudaStream_t stream) {
    if (cache.live || !width_ok(total)) return false;
    if (cache.device && cache.capacity >= total && cache.stream == stream) return true;
    if (cache.cooldown > 0) { --cache.cooldown; return false; }
    if (cache.release) cache.release(cache);
    size_t available = 0, size = 0;
    const size_t bytes = total * greedy_stride;
    // Never spend the final 128 MiB on an optional output cache. Fail back
    // to ordinary logits transfer and do not immediately retry a failed grow.
    if (cudaMemGetInfo(&available, &size) != cudaSuccess || available < bytes + (128u << 20) ||
            cudaMalloc(&cache.device, bytes) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&cache.host), total*sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        release_greedy(cache);
        cache.cooldown = 16;
        return false;
    }
    cache.capacity = total;
    cache.stream = stream;
    cache.release = release_greedy;
    cache.restore = restore_greedy;
    return true;
}

inline bool save_winners(ggml_backend_t backend, const ggml_tensor * output,
                         const choices * options, greedy_rows & cache) {
    if (!muse38kn::enabled(5) || !muse38kn::enabled(36) || !state.owner || !options ||
            !backend || !ggml_backend_is_cuda(backend) || backend->context != state.owner ||
            !output || !output->data || !width_ok(options->total) || options->total != state.total ||
            options->offset < 0 || options->offset > options->total - rows || options->offset % rows ||
            options->n_suppressed < 0 || options->n_suppressed > max_suppressed ||
            cache.live != greedy_rows::prefix(options->offset) || output->type != GGML_TYPE_F32 ||
            output->ne[0] != muse_verify::vocabulary || output->ne[1] != rows ||
            output->ne[2] != 1 || output->ne[3] != 1 || !ggml_is_contiguous(output)) return false;
    const int offset = options->offset;
    const bool last = offset + rows == options->total;
    if (state.next_offset != offset + (last ? 0 : rows) ||
            (!last && (state.scored != output || state.scored_data != output->data))) return false;
    auto * buffer = output->view_src ? output->view_src->buffer : output->buffer;
    if (!buffer || buffer->buft != ggml_backend_cuda_buffer_type(0)) return false;
    ggml_cuda_set_device(0);
    const auto stream = state.owner->stream();
    cudaStreamCaptureStatus capture{};
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) return false;
    if (!offset && !reserve_greedy(cache, options->total, stream)) return false;
    if (cache.capacity < options->total || !cache.device || !cache.host || cache.stream != stream) return false;
    if (last) {
        // No following graph to arm. Reduce the last rows without changing
        // the continuation decision or the recorded skipped suffix.
        reduce_stage<<<dim3(muse_verify::partitions, rows), muse_verify::threads, 0, stream>>>(
            static_cast<const float *>(output->data), output->nb[1]/sizeof(float), offset,
            state.device, state.partial);
        CUDA_CHECK(cudaGetLastError());
        auto wire = *options;
        wire.history = nullptr;
        decide<<<1, 32, 0, stream>>>(state.partial, wire, state.device);
        CUDA_CHECK(cudaGetLastError());
    }
    // The compute buffer will be reused by the next group. Make the raw
    // snapshot before that reuse, even when a strict winner is available.
    CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(cache.device) + offset*greedy_stride, output->data,
               rows*greedy_stride, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cache.host + offset, state.device->winners, rows*sizeof(int32_t),
               cudaMemcpyDeviceToHost, stream));
    cache.live = greedy_rows::prefix(offset + rows);
    state.scored = nullptr;
    state.scored_data = nullptr;
    if (last) state.owner = nullptr;
    return true;
}
} // namespace muse38kn_burst
#endif
