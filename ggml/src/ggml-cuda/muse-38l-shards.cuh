#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <unordered_map>

namespace muse38l {

class shard_cache {
public:
    explicit shard_cache(int secondary_device, size_t max_weight_bytes)
        : secondary_(secondary_device), budget_(max_weight_bytes) {}

    shard_cache(const shard_cache &) = delete;
    shard_cache & operator=(const shard_cache &) = delete;

    ~shard_cache() {
        // The owner drains both device streams and retires graph executions before teardown.
        if (!entries_.empty() && cudaSetDevice(secondary_) == cudaSuccess) {
            for (auto & slot : entries_) {
                cudaFree(slot.second.data);
            }
        }
        cudaSetDevice(0);
        if (staging_) {
            cudaFreeHost(staging_);
        }
    }

    size_t used_bytes() const { return used_; }

    bool ensure(const ggml_tensor & w, bool columns, int max_secondary, cudaStream_t main_stream) {
        layout shape;
        if (!describe(w, columns, max_secondary, shape)) {
            return false;
        }
        const auto found = entries_.find(&w);
        if (found != entries_.end()) {
            return match(found->second, w, columns) && found->second.count >= max_secondary;
        }
        if (blocked_ || shape.bytes > budget_ - used_) {
            return false;
        }

        int current = -1;
        cudaStreamCaptureStatus capture;
        if (cudaGetDevice(&current) != cudaSuccess || current != 0 ||
                cudaStreamIsCapturing(main_stream, &capture) != cudaSuccess ||
                capture != cudaStreamCaptureStatusNone) {
            return false;
        }
        cudaPointerAttributes attributes{};
        const auto pointer_status = cudaPointerGetAttributes(&attributes, w.data);
        if (pointer_status == cudaErrorInvalidValue) {
            cudaGetLastError();
        }
        if (pointer_status != cudaSuccess || attributes.type != cudaMemoryTypeDevice ||
                attributes.device != 0) {
            return false;
        }
        if (cudaSetDevice(secondary_) != cudaSuccess) {
            blocked_ = true;
            return false;
        }

        size_t free = 0;
        size_t total = 0;
        void * data = nullptr;
        const bool capacity = cudaMemGetInfo(&free, &total) == cudaSuccess &&
            free > reserve_bytes && shape.bytes <= free - reserve_bytes;
        const auto allocation = capacity ? cudaMalloc(&data, shape.bytes) : cudaErrorMemoryAllocation;
        if (capacity && allocation == cudaErrorMemoryAllocation) {
            cudaGetLastError();
        }

        cudaSetDevice(0);
        if (allocation != cudaSuccess) {
            // A smaller shard may fit in the remaining memory.
            return false;
        }
        if (!copy_suffix(w, shape, data, main_stream)) {
            cudaSetDevice(secondary_);
            cudaFree(data);
            cudaSetDevice(0);
            blocked_ = true;
            return false;
        }

        try {
            entries_.emplace(&w, entry{w.data, w.ne[0], w.ne[1], w.nb[1], w.type, columns,
                                      max_secondary, data, shape.row_bytes});
        } catch (const std::bad_alloc &) {
            cudaSetDevice(secondary_);
            cudaFree(data);
            cudaSetDevice(0);
            return false;
        }
        used_ += shape.bytes;
        return true;
    }

    bool split(const ggml_tensor & w, bool columns, int secondary,
            ggml_tensor & primary, ggml_tensor & other) const {
        layout shape;
        if (!describe(w, columns, secondary, shape) || &primary == &w || &other == &w ||
                &primary == &other) {
            return false;
        }
        const auto found = entries_.find(&w);
        if (found == entries_.end() || !match(found->second, w, columns) ||
                secondary > found->second.count) {
            return false;
        }

        const entry & shard = found->second;
        primary = w;
        other = w;
        if (columns) {
            primary.ne[0] -= secondary;
            other.ne[0] = secondary;
            other.nb[1] = shard.row_bytes;
            other.data = static_cast<char *>(shard.data) + shard.row_bytes - shape.row_bytes;
        } else {
            primary.ne[1] -= secondary;
            other.ne[1] = secondary;
            other.data = static_cast<char *>(shard.data) +
                size_t(shard.count - secondary)*shard.row_bytes;
        }
        primary.nb[2] = primary.nb[3] = primary.nb[1]*size_t(primary.ne[1]);
        other.nb[2] = other.nb[3] = other.nb[1]*size_t(other.ne[1]);
        return true;
    }

private:
    static constexpr size_t reserve_bytes = 256ull << 20;
    static constexpr size_t chunk_limit = 4ull << 20;

    struct layout {
        size_t row_bytes;
        size_t rows;
        size_t offset;
        size_t bytes;
    };

    struct entry {
        void * source_data;
        int64_t source_cols;
        int64_t source_rows;
        size_t source_pitch;
        ggml_type type;
        bool columns;
        int count;
        void * data;
        size_t row_bytes;
    };

    static bool match(const entry & cached, const ggml_tensor & w, bool columns) {
        return cached.source_data == w.data && cached.source_cols == w.ne[0] &&
            cached.source_rows == w.ne[1] && cached.source_pitch == w.nb[1] &&
            cached.type == w.type && cached.columns == columns;
    }

    static bool describe(const ggml_tensor & w, bool columns, int count, layout & out) {
        if (count <= 0 || count % 256 || !w.data || !w.buffer || w.extra || w.view_src ||
                w.op != GGML_OP_NONE || (w.flags & GGML_TENSOR_FLAG_PARAM) ||
                w.ne[2] != 1 || w.ne[3] != 1 || w.ne[0] <= 0 || w.ne[1] <= 0 ||
                w.ne[0] > INT32_MAX || w.ne[1] > INT32_MAX || w.ne[0] % 256 ||
                !ggml_is_quantized(w.type) || !ggml_is_contiguous(&w) ||
                ggml_backend_buffer_get_usage(w.buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        const int64_t total = w.ne[columns ? 0 : 1];
        if (total % 256 || count >= total) {
            return false;
        }

        out.row_bytes = columns ? ggml_row_size(w.type, count) : w.nb[1];
        out.rows = columns ? size_t(w.ne[1]) : size_t(count);
        if (!out.row_bytes || out.row_bytes > w.nb[1] ||
                out.rows > (std::numeric_limits<size_t>::max)() / out.row_bytes) {
            return false;
        }

        out.offset = columns ? w.nb[1] - out.row_bytes : size_t(total - count)*w.nb[1];
        out.bytes = out.row_bytes*out.rows;
        return true;
    }

    bool copy_suffix(const ggml_tensor & w, const layout & shape, void * data,
            cudaStream_t main_stream) {
        if (shape.row_bytes > chunk_limit) {
            return false;
        }
        if (!staging_) {
            const auto status = cudaMallocHost(&staging_, chunk_limit);
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError();
            }
            if (status != cudaSuccess) {
                return false;
            }
        }
        const size_t rows_per_chunk = chunk_limit/shape.row_bytes;
        const auto * source = static_cast<const char *>(w.data) + shape.offset;
        auto * target = static_cast<char *>(data);
        for (size_t row = 0; row < shape.rows; row += rows_per_chunk) {
            const size_t rows = std::min(rows_per_chunk, shape.rows - row);
            if (cudaMemcpy2DAsync(staging_, shape.row_bytes, source + row*w.nb[1],
                    w.nb[1], shape.row_bytes, rows, cudaMemcpyDeviceToHost, main_stream) != cudaSuccess ||
                    cudaStreamSynchronize(main_stream) != cudaSuccess) {
                return false;
            }
            if (cudaSetDevice(secondary_) != cudaSuccess) {
                return false;
            }
            const auto copied = cudaMemcpy(target + row*shape.row_bytes, staging_,
                    shape.row_bytes*rows, cudaMemcpyHostToDevice);
            cudaSetDevice(0);
            if (copied != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    int secondary_;
    size_t budget_;
    size_t used_ = 0;
    bool blocked_ = false;
    void * staging_ = nullptr;
    // The owner replaces this cache when canonical source weights are uploaded or released.
    std::unordered_map<const ggml_tensor *, entry> entries_;
};

} // namespace muse38l

