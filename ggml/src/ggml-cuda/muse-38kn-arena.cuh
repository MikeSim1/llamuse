#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace muse38kn_scratch {

constexpr size_t min_shared_bytes = 8u << 20;
constexpr size_t max_shared_bytes = 96u << 20;

struct request {
    size_t workspace = 0;
    size_t tensor_tail = 0;
    bool shared = false;
};

constexpr request plan(size_t bytes, size_t causal_rows, bool eligible) {
    if (!eligible || bytes < min_shared_bytes || bytes > max_shared_bytes || causal_rows > bytes / sizeof(uint16_t)) {
        return {bytes, bytes, false};
    }

    // If the arena cannot grow, a compact causal node still needs space for
    // one complete mask row. Other mapped paths can consume their KV in place.
    return {bytes, causal_rows * sizeof(uint16_t), true};
}

class arena {
public:
    arena() = default;
    arena(const arena &) = delete;
    arena & operator=(const arena &) = delete;

    ~arena() {
        if (!buffer_) {
            return;
        }
        int previous = -1;
        (void) cudaGetDevice(&previous);
        if (cudaSetDevice(device_) == cudaSuccess) {
            (void) cudaFree(buffer_);
            if (previous >= 0 && previous != device_) {
                (void) cudaSetDevice(previous);
            }
        }
    }

    // Keep the arena on one inference stream. Scratch used by worker streams
    // must be joined onto this stream before releasing the host-side lease.
    cudaError_t borrow(int device, cudaStream_t stream, size_t bytes, char *& data) {
        const std::lock_guard<std::mutex> lock(mutex_);
        data = nullptr;
        if (leased_ || !stream || !bytes || bytes > max_shared_bytes ||
                (stream_ && (stream_ != stream || device_ != device))) {
            return cudaSuccess;
        }
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (const auto err = cudaStreamIsCapturing(stream, &capture); err != cudaSuccess) {
            return err;
        }
        if (capture != cudaStreamCaptureStatusNone) {
            return cudaSuccess;
        }
        if (bytes > capacity_) {
            int current_device = -1;
            if (const auto err = cudaGetDevice(&current_device); err != cudaSuccess) {
                return err;
            }
            if (current_device != device || (failed_ && bytes >= failed_)) {
                return cudaSuccess;
            }
            if (buffer_) {
                if (const auto err = cudaFree(buffer_); err != cudaSuccess) {
                    return err;
                }
                buffer_ = nullptr;
                capacity_ = 0;
            }
            if (const auto err = cudaMalloc(&buffer_, bytes); err != cudaSuccess) {
                if (err != cudaErrorMemoryAllocation) {
                    return err;
                }
                (void) cudaGetLastError();
                failed_ = bytes;
                return cudaSuccess;
            }
            capacity_ = bytes;
            stream_ = stream;
            device_ = device;
        }
        data = static_cast<char *>(buffer_);
        leased_ = true;
        return cudaSuccess;
    }

    void release() {
        const std::lock_guard<std::mutex> lock(mutex_);
        assert(leased_);
        leased_ = false;
    }

private:
    std::mutex mutex_;
    void * buffer_ = nullptr;
    cudaStream_t stream_ = nullptr;
    int device_ = -1;
    size_t capacity_ = 0;
    size_t failed_ = 0;
    bool leased_ = false;
};

} // namespace muse38kn_scratch
