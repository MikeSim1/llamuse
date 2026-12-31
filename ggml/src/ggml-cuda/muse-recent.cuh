#pragma once

#include "ggml-backend.h"
#include "muse-lc-prefix.h"
#include "muse-38g-mixed.cuh"
#include "dense-attention-policy.h"
#include "../muse-38kn.h"
#include "../muse-38kn-kv-budget.h"
#include "../muse-fastpp.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

// The host allocation remains authoritative. The cache holds one contiguous
// logical interval per tensor, split at the physical ring wrap if necessary.
struct muse_lc_recent_range {
    const char * data = nullptr;
    int rows = 0;
    int first = 0;
    int end = 0;
    const char * prefix = nullptr;
    int prefix_end = 0;
};

// The diagnostic reference always reads the original mapped allocation.
static thread_local bool muse_lc_reference = false;

static __device__ __forceinline__ const char * muse_lc_recent_row(
        muse_lc_recent_range view, const char * host_base, int row, size_t row_bytes) {
    if (view.data && row >= view.first && row < view.end) {
        return view.data + size_t(row % view.rows) * row_bytes;
    }
    if (view.prefix && row < view.prefix_end) {
        return view.prefix + size_t(row) * row_bytes;
    }
    return host_base + size_t(row) * row_bytes;
}

inline int muse_lc_recent_rows() {
    static const int rows = [] {
        const char * value = std::getenv("MUSE_LC_RECENT");
        if (!value || !*value) {
            return 0;
        }
        char * end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        return *end == '\0' && requested >= 256 && requested <= 1048576 && requested % 256 == 0
            ? int(requested) : 0;
    }();
    return rows;
}

namespace muse_lc_resident {

inline int prefix_rows() {
    static const int rows = [] {
        const char * value = std::getenv("MUSE_LC_38D_PREFIX");
        if (!value || !*value) {
            return 0;
        }
        char * end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        return *end == '\0' && requested >= 256 && requested <= 131072 && requested % 256 == 0
            ? int(requested) : 0;
    }();
    return rows;
}

struct entry {
    muse_lc_recent_range view;
    prefix_validity prefix;
    bool prefix_attempted = false;
    int allocated_prefix_rows = 0;
    bool borrowed = false;
    bool borrowed_recent = false;
    bool tail_attempted = false;
    size_t row_bytes = 0;
    int device = -1;
    int dirty_first = 0;
    int dirty_end = 0;

    void invalidate(int first, int end) {
        prefix.invalidate(first, end);
        first = std::max(view.first, first);
        end = std::min(view.end, end);
        if (first < end) {
            dirty_first = dirty_first < dirty_end ? std::min(dirty_first, first) : first;
            dirty_end = std::max(dirty_end, end);
        }
    }
};

struct registry {
    std::mutex mutex;
    std::unordered_map<const void *, entry> tensors;
    std::unordered_map<const void *, muse38kn_kv::placement> placement;
};

inline registry & state() {
    static registry cache;
    return cache;
}

// The short-window GPU tensor and mapped tensor have the same owner. Their
// addresses remain stable until that cache is released. Reuse its allocation
// across the transition to sparse attention instead of allocating a second copy.
inline void borrow(const void * base, const void * local, size_t rows, size_t pitch) {
    const bool dynamic = muse38kn::enabled(27) && muse_gsq_fastpp();
    const auto configured = size_t(prefix_rows());
    if (!base || !local || !muse_lc_recent_rows() || !configured || pitch != 144 ||
        (rows != configured && (!dynamic || !rows || rows > configured || rows % muse38kn_kv::rows_per_page))) {
        return;
    }
    auto & cache = state();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto & e = cache.tensors[base];
    if (e.prefix_attempted && !e.borrowed) return;
    e.borrowed = e.prefix_attempted = true;
    e.allocated_prefix_rows = int(rows);
    e.prefix = {};
    e.view.prefix = static_cast<const char *>(local);
    if (dynamic && (!e.view.data || e.borrowed_recent)) {
        const auto layout = muse38kn_kv::split_prefix(int(rows), muse_lc_recent_rows());
        e.borrowed_recent = layout.recent_rows > 0;
        e.tail_attempted = e.borrowed_recent;
        e.row_bytes = pitch;
        e.allocated_prefix_rows = layout.head_rows;
        e.view.data = e.borrowed_recent ? e.view.prefix + layout.recent_offset(pitch) : nullptr;
        e.view.rows = layout.recent_rows;
        e.view.first = e.view.end = e.dirty_first = e.dirty_end = 0;
    }
    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        GGML_LOG_INFO("Muse LC 38d reusing the %zu-row CUDA prefix for long attention\n", rows);
    }
}

inline bool eligible(const ggml_tensor * t) {
    if (!t || !t->data || !t->buffer || !t->view_src || t->view_offs != 0 ||
        t->ne[0] != 128 || t->ne[1] <= 0 || t->ne[1] > 1048576 || t->ne[2] != 2 || t->ne[3] != 1 ||
        (t->type != GGML_TYPE_Q4_0 && t->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    const size_t pitch = t->type == GGML_TYPE_Q4_0 ? 144 : 272;
    return t->nb[1] == pitch && t->nb[2] == pitch / 2 &&
        t->data == t->view_src->data && std::strcmp(
            ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)), "CUDA0_Mapped_KV") == 0;
}

inline bool dynamic(const ggml_tensor * t) {
    return muse38kn::enabled(27) && muse_gsq_fastpp() && eligible(t) && t->type == GGML_TYPE_Q4_0 &&
        t->view_src->ne[1] >= 262144 &&
        ggml_backend_buffer_get_size(t->buffer) >=
            size_t(muse38kn_kv::full_layers) * 2 * t->view_src->ne[1] * t->nb[1];
}

inline int transfer_slots() {
    const char * transfer_mode = std::getenv("MUSE_38I_TRANSFER");
    if (!transfer_mode || std::strcmp(transfer_mode, "1") != 0) return 0;
    const int original = dense_attention::parameter("MUSE_LC_38C_HOT", 0, 0, 65536, 256) / 256;
    const int transfer = muse38g::integer("MUSE_38I_PAGE_ROWS", 60 * 256, 0, 60 * 256) / 256;
    return std::max(0, std::min(original - 1, transfer));
}

// Size the ring and bank together after both models and the GPU prefix are loaded.
inline muse38kn_kv::placement budget_locked(registry & cache, const ggml_tensor * t) {
    const auto owner = ggml_backend_buffer_get_base(t->buffer);
    auto [it, first] = cache.placement.try_emplace(owner);
    if (first) {
        size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const auto tier = cache.tensors.find(t->data);
        const int borrowed = tier != cache.tensors.end() && tier->second.borrowed_recent ? tier->second.view.rows : 0;
        it->second = muse38kn_kv::mapped_budget(free_bytes, t->nb[1], borrowed ? 0 : muse_lc_recent_rows(), transfer_slots());
        GGML_LOG_INFO("Muse selected %d dedicated and %d borrowed recent rows, and %d historical slots per global layer with %.1f MiB free\n",
            it->second.recent_rows, borrowed, it->second.historical_slots, free_bytes / double(muse38kn_kv::mib));
    }
    return it->second;
}

inline muse38kn_kv::placement budget(const ggml_tensor * t) {
    auto & cache = state();
    const std::lock_guard<std::mutex> lock(cache.mutex);
    return budget_locked(cache, t);
}

// Upload the exposed or dirty part of a window from the host allocation.
// The destination starts over at ring slot zero when the row index wraps.
inline void refresh(const void * host, entry & e, int first, int end, cudaStream_t stream) {
    while (first < end) {
        const auto span = muse38kn_kv::ring_span(first, end, e.view.rows);
        CUDA_CHECK(cudaMemcpyAsync(const_cast<char *>(e.view.data) + size_t(span.slot) * e.row_bytes,
            static_cast<const char *>(host) + size_t(first) * e.row_bytes,
            size_t(span.rows) * e.row_bytes, cudaMemcpyHostToDevice, stream));
        first += span.rows;
    }
}

} // namespace muse_lc_resident

inline void muse_lc_recent_dirty(const void * base, int first, int count) {
    muse_38g_mixed::dirty(base, first, count);
    if (!muse_lc_recent_rows() || !base || count == 0) {
        return;
    }
    auto & cache = muse_lc_resident::state();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto it = cache.tensors.find(base);
    if (it == cache.tensors.end()) {
        return;
    }
    if (count < 0) {
        it->second.view.first = it->second.view.end = 0;
        it->second.dirty_first = it->second.dirty_end = 0;
        it->second.prefix = {};
    } else {
        it->second.invalidate(first, int(std::min<int64_t>(int64_t(first) + count, 1048576)));
    }
}

// For host-side tensor APIs that address arbitrary bytes through ggml views.
inline void muse_lc_recent_dirty_bytes(const void * start, size_t size) {
    if (!muse_lc_recent_rows() || !start || !size) {
        return;
    }
    auto & cache = muse_lc_resident::state();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(start);
    const uintptr_t end = begin + size;
    for (auto & item : cache.tensors) {
        auto & e = item.second;
        const uintptr_t base = reinterpret_cast<uintptr_t>(item.first);
        if (!e.row_bytes) {
            continue;
        }
        const int first = e.prefix.end ? 0 : e.view.first;
        const int stop = std::max(e.view.end, e.prefix.end);
        const uintptr_t lo = std::max(begin, base + size_t(first) * e.row_bytes);
        const uintptr_t hi = std::min(end, base + size_t(stop) * e.row_bytes);
        if (lo < hi) {
            e.invalidate(int((lo - base) / e.row_bytes),
                int((hi - base + e.row_bytes - 1) / e.row_bytes));
        }
    }
}

// The owner must finish outstanding work before releasing its mapped allocation.
inline void muse_lc_recent_free(const void * start, size_t size, bool recent_only = false) {
    if (!recent_only) muse_38g_mixed::release(start, size);
    if (!muse_lc_recent_rows() || !start || !size) {
        return;
    }
    auto & cache = muse_lc_resident::state();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(start);
    for (auto it = cache.placement.begin(); it != cache.placement.end();) {
        const auto address = reinterpret_cast<uintptr_t>(it->first);
        if (address >= begin && address - begin < size) it = cache.placement.erase(it);
        else ++it;
    }
    for (auto it = cache.tensors.begin(); it != cache.tensors.end();) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
        if (base >= begin && base - begin < size) {
            if (it->second.view.data && !it->second.borrowed_recent) {
                ggml_cuda_set_device(it->second.device);
                CUDA_CHECK(cudaFree(const_cast<char *>(it->second.view.data)));
            }
            if (it->second.view.prefix && !it->second.borrowed) {
                ggml_cuda_set_device(it->second.device);
                CUDA_CHECK(cudaFree(const_cast<char *>(it->second.view.prefix)));
            }
            it = cache.tensors.erase(it);
        } else {
            ++it;
        }
    }
}

// Call on the attention stream after the K/V writes. A consumer on a copy
// stream must wait for an event recorded after this call.
inline void muse_lc_recent_prepare(const ggml_tensor * t, cudaStream_t stream) {
    const int rows = muse_lc_recent_rows();
    if (!rows || !muse_lc_resident::eligible(t)) {
        return;
    }

    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    GGML_ASSERT(capture == cudaStreamCaptureStatusNone);

    auto & cache = muse_lc_resident::state();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto & e = cache.tensors[t->data];
    auto & view = e.view;

    if (!e.tail_attempted) {
        e.tail_attempted = true;
        int device = -1;
        CUDA_CHECK(cudaGetDevice(&device));
        const bool dynamic = muse_lc_resident::dynamic(t);
        const int capacity = dynamic ? muse_lc_resident::budget_locked(cache, t).recent_rows : rows;
        if (dynamic) {
            e.device = device;
            e.row_bytes = t->nb[1];
            // The prefix is owned by the context. Under pressure there may
            // be no borrowed prefix, and duplicating mapped rows defeats the budget.
            e.prefix_attempted = true;
        }
        if (capacity > 0) {
            void * ptr = nullptr;
            const cudaError_t status = cudaMalloc(&ptr, size_t(capacity) * t->nb[1]);
            if (status == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                GGML_LOG_WARN("Muse recent KV could not allocate %.2f MiB on CUDA%d. Using mapped RAM for this tensor.\n",
                    size_t(capacity) * t->nb[1] / 1048576.0, device);
                if (!dynamic) return;
            } else {
                CUDA_CHECK(status);
                e.device = device;
                e.row_bytes = t->nb[1];
                view.data = static_cast<const char *>(ptr);
                view.rows = capacity;
                static std::atomic<bool> announced{false};
                if (!announced.exchange(true)) {
                    GGML_LOG_INFO("Muse recent KV active on CUDA%d, up to %d rows per global cache tensor\n", device, view.rows);
                }
            }
        }
    }
    if (!view.data && (!view.prefix || !muse_lc_resident::dynamic(t))) return;

    const int end = int(t->ne[1]);
    const int first = view.data ? std::max(0, end - view.rows) : end;
    const int prefix_rows = muse_lc_resident::prefix_rows();
    if (view.data && prefix_rows && end > 65536 && !e.prefix_attempted) {
        e.prefix_attempted = true;
        void * ptr = nullptr;
        const cudaError_t status = cudaMalloc(&ptr, size_t(prefix_rows) * e.row_bytes);
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                GGML_LOG_WARN("Muse LC 38d could not allocate a GPU prefix. Using mapped RAM for this tensor.\n");
            }
        } else {
            CUDA_CHECK(status);
            view.prefix = static_cast<const char *>(ptr);
            e.allocated_prefix_rows = prefix_rows;
            static std::atomic<bool> announced{false};
            if (!announced.exchange(true)) {
                GGML_LOG_INFO("Muse LC 38d prefix cache active on CUDA%d, up to %d rows per global cache tensor\n",
                    e.device, prefix_rows);
            }
        }
    }
    if (view.prefix) {
        const int stop = std::min(e.allocated_prefix_rows, first / 256 * 256);
        auto * dest = const_cast<char *>(view.prefix);
        const auto * host = static_cast<const char *>(t->data);
        e.prefix.prepare(stop, [&](int row, int count) {
            const size_t offset = size_t(row) * e.row_bytes;
            CUDA_CHECK(cudaMemcpyAsync(dest + offset, host + offset, size_t(count) * e.row_bytes,
                cudaMemcpyHostToDevice, stream));
        });
    }
    if (!view.data) return;
    const int overlap_first = std::max(first, view.first);
    const int overlap_end = std::min(end, view.end);
    if (overlap_first >= overlap_end) {
        muse_lc_resident::refresh(t->data, e, first, end, stream);
    } else {
        muse_lc_resident::refresh(t->data, e, first, overlap_first, stream);
        muse_lc_resident::refresh(t->data, e, std::max(overlap_first, e.dirty_first),
            std::min(overlap_end, e.dirty_end), stream);
        muse_lc_resident::refresh(t->data, e, overlap_end, end, stream);
    }
    view.first = first;
    view.end = end;
    e.dirty_first = e.dirty_end = 0;
}

inline muse_lc_recent_range muse_lc_recent_view(const ggml_tensor * t) {
    if (!muse_lc_recent_rows() || muse_lc_reference) {
        return {};
    }
    auto & cache = muse_lc_resident::state();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto it = cache.tensors.find(t->data);
    if (it == cache.tensors.end() || it->second.row_bytes != t->nb[1] ||
            it->second.dirty_first < it->second.dirty_end) {
        return {};
    }
    auto view = it->second.view;
    view.prefix_end = it->second.prefix.clean_end();
    return view;
}

inline void muse_lc_copy(const ggml_tensor * t, void * dst, int first, int count, cudaStream_t stream) {
    const auto view = muse_lc_recent_view(t);
    const size_t pitch = t->nb[1];
    const int end = first + count;
    const int prefix_end = view.prefix ? std::min(end, view.prefix_end) : first;
    const int start = std::max(first, prefix_end);
    const int device_first = std::max(start, view.first);
    const int device_end = std::min(end, view.end);
    const char * host = static_cast<const char *>(t->data);
    char * output = static_cast<char *>(dst);
    auto ram = [&](int row, int rows) {
        if (rows > 0) {
            CUDA_CHECK(cudaMemcpyAsync(output + size_t(row - first) * pitch, host + size_t(row) * pitch,
                size_t(rows) * pitch, cudaMemcpyDefault, stream));
        }
    };
    if (prefix_end > first) {
        CUDA_CHECK(cudaMemcpyAsync(output, view.prefix + size_t(first) * pitch,
            size_t(prefix_end - first) * pitch, cudaMemcpyDeviceToDevice, stream));
    }
    if (!view.data || device_first >= device_end) {
        ram(start, end - start);
        return;
    }
    ram(start, device_first - start);
    for (int row = device_first; row < device_end;) {
        const int slot = row % view.rows;
        const int rows = std::min(device_end - row, view.rows - slot);
        CUDA_CHECK(cudaMemcpyAsync(output + size_t(row - first) * pitch, view.data + size_t(slot) * pitch,
            size_t(rows) * pitch, cudaMemcpyDeviceToDevice, stream));
        row += rows;
    }
    ram(device_end, end - device_end);
}
