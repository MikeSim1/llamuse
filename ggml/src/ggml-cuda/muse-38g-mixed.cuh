#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "common.cuh"
#include "muse-38g.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace muse_38g_mixed {

constexpr int columns = 256;
constexpr int page_rows = 256;
constexpr int min_context = 65536;
constexpr int max_context = 1048576;
constexpr int max_batch = 256;
constexpr int max_selected = 32768;

struct view {
    half * data = nullptr;
    int * tags = nullptr;
    int capacity = 0;
};

struct cache_entry {
    view gpu;
    int device = -1;
    int count = 0;
    int dirty_first = 0;
    int dirty_end = 0;
};

struct registry {
    std::mutex mutex;
    std::unordered_map<const void *, cache_entry> entries;
};

inline registry & cache() {
    static registry state;
    return state;
}

inline bool enabled() {
    static const bool active = muse38g::enabled("MUSE_38G_MIXED");
    return active;
}

inline int capacity() {
    static const int rows = muse38g::integer("MUSE_38G_MIXED_ROWS", 2048, 256, 8192) / page_rows * page_rows;
    return rows;
}

inline bool mapped(const ggml_tensor * t) {
    return t && t->buffer && t->data && t->type == GGML_TYPE_Q4_0 &&
        std::strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)), "CUDA0_Mapped_KV") == 0;
}

inline bool eager_stream(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status == cudaStreamCaptureStatusNone;
}

static __global__ void invalidate_tags(view ring, int first, int end) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < ring.capacity && ring.tags[slot] >= first && ring.tags[slot] < end) {
        ring.tags[slot] = -1;
    }
}

inline void apply_pending(cache_entry & e, cudaStream_t stream) {
    if (e.gpu.data && e.dirty_first < e.dirty_end) {
        invalidate_tags<<<(e.gpu.capacity + 127)/128, 128, 0, stream>>>(e.gpu, e.dirty_first, e.dirty_end);
        CUDA_CHECK(cudaGetLastError());
    }
    e.dirty_first = e.dirty_end = 0;
}

inline void dirty(const void * base, int first, int count) {
    if (!enabled() || !base || count == 0) return;

    auto & state = cache();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.entries.find(base);
    if (found == state.entries.end()) return;

    auto & e = found->second;
    const int begin = count < 0 ? 0 : std::clamp(first, 0, e.count);
    const int end = count < 0 ? e.count : int(std::clamp<int64_t>(int64_t(first) + count, 0, e.count));
    if (begin >= end) return;
    e.dirty_first = e.dirty_first < e.dirty_end ? std::min(e.dirty_first, begin) : begin;
    e.dirty_end = std::max(e.dirty_end, end);
}

inline void release(const void * start, size_t size) {
    if (!enabled() || !start || !size) return;

    auto & state = cache();
    std::lock_guard<std::mutex> lock(state.mutex);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(start);
    for (auto it = state.entries.begin(); it != state.entries.end();) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
        if (base >= begin && base - begin < size) {
            if (it->second.gpu.data) {
                ggml_cuda_set_device(it->second.device);
                CUDA_CHECK(cudaFree(it->second.gpu.data));
            }
            it = state.entries.erase(it);
        } else {
            ++it;
        }
    }
}

template<class Idx>
static __global__ void store(view ring, const float * source, const Idx * indices,
        int64_t source_stride, int count, int nrows) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    const int64_t position = indices[row];
    if (position < 0 || position >= nrows) return;
    const int slot = int(position % ring.capacity);

    // A wrapped or noncontiguous batch can address a ring slot twice.
    __shared__ bool writable;
    if (col == 0) {
        bool last = true;
        bool duplicate = false;
        for (int i = 0; i < count; ++i) {
            const int64_t other = indices[i];
            if (i == row || other < 0 || other >= nrows || other % ring.capacity != slot) continue;
            if (i > row) {
                last = false;
                break;
            }
            duplicate |= other == position;
        }
        writable = last && !duplicate;
        if (last) ring.tags[slot] = duplicate ? -1 : int(position);
    }
    __syncthreads();
    if (writable) ring.data[size_t(slot) * columns + col] = __float2half_rn(source[row * source_stride + col]);
}

inline void capture_write(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!enabled() || ctx.device != 0 || !mapped(dst) ||
            dst->ne[0] != columns || dst->ne[1] <= min_context || dst->ne[1] > max_context ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || dst->view_offs != 0 ||
            dst->nb[1] != ggml_row_size(GGML_TYPE_Q4_0, columns)) return;

    const auto * input = dst->src[0];
    const auto * ids = dst->src[1];
    if (input->type != GGML_TYPE_F32 || input->ne[0] != columns || input->ne[1] < 1 || input->ne[1] > max_batch ||
            input->ne[2] != 1 || input->ne[3] != 1 || input->nb[0] != sizeof(float) ||
            input->nb[1] % sizeof(float) || !ggml_is_contiguous(ids) || ggml_nelements(ids) != input->ne[1]) return;

    const auto stream = ctx.stream();
    if (!eager_stream(stream)) return;

    auto & state = cache();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto [it, fresh] = state.entries.try_emplace(dst->data);
    auto & record = it->second;
    if (fresh) {
        record.count = int(dst->ne[1]);
        const int cap = capacity();
        const auto data_bytes = size_t(cap) * columns * sizeof(half);
        const auto bytes = data_bytes + size_t(cap) * sizeof(int);
        size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes < bytes + 64 * 1024 * 1024) return;
        void * memory = nullptr;
        const auto status = cudaMalloc(&memory, bytes);
        if (status == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) GGML_LOG_WARN("Muse 38g mixed KV allocation failed, using mapped Q4 rows\n");
            return;
        }
        CUDA_CHECK(status);
        record.device = ctx.device;
        record.gpu = {static_cast<half *>(memory), reinterpret_cast<int *>(static_cast<char *>(memory) + data_bytes), cap};
        CUDA_CHECK(cudaMemsetAsync(record.gpu.tags, -1, size_t(cap) * sizeof(int), stream));
    }
    if (!record.gpu.data || record.device != ctx.device || record.count != dst->ne[1]) return;

    apply_pending(record, stream);
    const auto * values = static_cast<const float *>(input->data);
    const auto stride = input->nb[1] / sizeof(float);
    if (ids->type == GGML_TYPE_I64) {
        store<<<input->ne[1], columns, 0, stream>>>(record.gpu, values, static_cast<const int64_t *>(ids->data),
                                                   stride, int(input->ne[1]), record.count);
    } else {
        store<<<input->ne[1], columns, 0, stream>>>(record.gpu, values, static_cast<const int32_t *>(ids->data),
                                                   stride, int(input->ne[1]), record.count);
    }
    CUDA_CHECK(cudaGetLastError());
}

inline view get(const void * base, ggml_backend_cuda_context & ctx) {
    auto & state = cache();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto it = state.entries.find(base);
    if (it == state.entries.end() || it->second.device != ctx.device) return {};
    apply_pending(it->second, ctx.stream());
    return it->second.gpu;
}

} // namespace muse_38g_mixed
#endif
