#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace muse38l {

struct graph_key {
    std::array<uint64_t, 24> words{};
};

struct graph_statistics {
    uint64_t eager = 0;
    uint64_t captures = 0;
    uint64_t hits = 0;
    uint64_t failures = 0;
    uint64_t evictions = 0;
};

// The caller owns all pointers and compute workspace represented by the key.
// Use one cache with a dedicated stream and a deterministic workspace allocator.
// The callback may enqueue asynchronous compute on that stream only.
class replay_cache {
    static constexpr size_t ways = 4;
    static constexpr size_t max_capacity = 512;

    struct entry {
        graph_key key{};
        cudaGraphExec_t exec = nullptr;
        uint64_t last_use = 0;
        bool capture_failed = false;
    };

    int device_;
    cudaStream_t stream_ = nullptr;
    std::vector<entry> entries_;
    uint64_t tick_ = 0;
    graph_statistics stats_{};

    static uint64_t mix(uint64_t n) {
        n ^= n >> 30;
        n *= UINT64_C(0xbf58476d1ce4e5b9);
        n ^= n >> 27;
        n *= UINT64_C(0x94d049bb133111eb);
        return n ^ (n >> 31);
    }

    static uint64_t hash(const graph_key & key) {
        uint64_t value = UINT64_C(0x9e3779b97f4a7c15);
        for (uint64_t word : key.words) {
            value = mix(value + word + UINT64_C(0x9e3779b97f4a7c15));
        }
        return value;
    }

    static void check(cudaError_t status) {
        if (status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    static void recover_capture(cudaError_t status) {
        switch (status) {
            case cudaSuccess:
                return;
            case cudaErrorStreamCaptureUnsupported:
            case cudaErrorStreamCaptureInvalidated:
            case cudaErrorNotSupported:
            case cudaErrorMemoryAllocation:
                (void)cudaGetLastError();
                return;
            default:
                check(status);
        }
    }

    bool eager(entry * saved, void * opaque, void (*submit)(void *)) {
        if (saved) {
            saved->capture_failed = true;
            ++stats_.failures;
        }
        ++stats_.eager;
        submit(opaque);
        return false;
    }

    bool run_impl(cudaStream_t stream, const graph_key & key, void * opaque, void (*submit)(void *)) {
        int current = -1;
        check(cudaGetDevice(&current));
        if (current != device_) {
            throw std::logic_error("38l graph cache called on the wrong CUDA device");
        }

        if (!stream || (stream_ && stream_ != stream) || entries_.empty()) {
            return eager(nullptr, opaque, submit);
        }

        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(stream, &capture));
        if (capture == cudaStreamCaptureStatusInvalidated) {
            check(cudaErrorStreamCaptureInvalidated);
        }
        if (capture == cudaStreamCaptureStatusActive) {
            return eager(nullptr, opaque, submit);
        }
        stream_ = stream;

        const size_t at = (hash(key) % (entries_.size() / ways)) * ways;
        entry * slot = &entries_[at];
        entry * saved = nullptr;
        for (size_t i = at; i < at + ways; ++i) {
            auto & e = entries_[i];
            if (e.last_use && e.key.words == key.words) {
                saved = &e;
                break;
            }
            if (e.last_use < slot->last_use) {
                slot = &e;
            }
        }

        if (!saved) {
            if (slot->exec) {
                check(cudaGraphExecDestroy(slot->exec));
                ++stats_.evictions;
            }
            *slot = entry{};
            slot->key = key;
            slot->last_use = ++tick_;
            return eager(nullptr, opaque, submit);
        }

        saved->last_use = ++tick_;
        if (saved->capture_failed) {
            return eager(nullptr, opaque, submit);
        }

        if (saved->exec) {
            check(cudaGraphLaunch(saved->exec, stream));
            ++stats_.hits;
            return true;
        }

        const cudaError_t begin = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (begin != cudaSuccess) {
            recover_capture(begin);
            return eager(saved, opaque, submit);
        }

        cudaGraph_t graph = nullptr;
        try {
            submit(opaque);
        } catch (...) {
            const cudaError_t end = cudaStreamEndCapture(stream, &graph);
            if (graph) {
                (void)cudaGraphDestroy(graph);
            }
            saved->capture_failed = true;
            ++stats_.failures;
            if (end == cudaErrorStreamCaptureInvalidated) {
                (void)cudaGetLastError();
            }
            throw;
        }

        const cudaError_t end = cudaStreamEndCapture(stream, &graph);
        cudaGraphExec_t exec = nullptr;
        size_t nodes = 0;
        cudaError_t inst = end;
        if (inst == cudaSuccess && graph) {
            inst = cudaGraphGetNodes(graph, nullptr, &nodes);
            if (inst == cudaSuccess && nodes != 0) {
                inst = cudaGraphInstantiateWithFlags(&exec, graph, 0);
            }
        }
        if (graph) {
            check(cudaGraphDestroy(graph));
        }
        if (inst != cudaSuccess || !exec) {
            if (exec) {
                check(cudaGraphExecDestroy(exec));
            }
            recover_capture(inst);
            return eager(saved, opaque, submit);
        }
        saved->exec = exec;
        check(cudaGraphLaunch(exec, stream));
        ++stats_.captures;
        return true;
    }

public:
    explicit replay_cache(int device, size_t capacity = 192)
        : device_(device),
          entries_(std::min(capacity, max_capacity) / ways * ways) {}

    replay_cache(const replay_cache &) = delete;
    replay_cache & operator=(const replay_cache &) = delete;

    ~replay_cache() {
        invalidate();
    }

    // Quiesce work before releasing any device storage referenced by entries.
    // A new allocation at a reused address must not inherit an old key.
    void invalidate() noexcept {
        int previous = -1;
        const bool have_device = cudaGetDevice(&previous) == cudaSuccess;
        if (have_device && previous != device_ && cudaSetDevice(device_) != cudaSuccess) {
            return;
        }
        for (auto & e : entries_) {
            if (e.exec) {
                (void)cudaGraphExecDestroy(e.exec);
            }
            e = entry{};
        }
        if (have_device && previous != device_) {
            (void)cudaSetDevice(previous);
        }
        stream_ = nullptr;
        tick_ = 0;
    }

    graph_statistics statistics() const noexcept {
        return stats_;
    }

    template<typename Fn>
    bool run(cudaStream_t stream, const graph_key & key, Fn && enqueue) {
        // Passing a reference through the thunk avoids copying captured state.
        auto callback = [&enqueue] { enqueue(); };
        return run_impl(stream, key, &callback, [](void * p) {
            (*static_cast<decltype(callback) *>(p))();
        });
    }
};

} // namespace muse38l
