#pragma once

#include "iq3s_projection.cuh"
#include "../dual/dual_projection.cuh"

namespace muse_head {

// Instances are owned by one graph/server worker. Report dispatch errors to the
// graph owner. A failure after submission can leave part of the destination
// written. The caller must discard it and drain this object before retrying.
class split_projection {
public:
    enum class primary_weights { upload_canonical, caller_owned };

    split_projection() = default;
    split_projection(const split_projection &) = delete;
    split_projection &operator=(const split_projection &) = delete;
    ~split_projection() { (void) close(); }

    cudaError_t init(int primary, int secondary, const void *host_tensor,
                     std::size_t tensor_bytes, int tail_rows, int max_tokens,
                     const std::uint32_t *host_grid, reference_decoder reference,
                     bool allow_peer, primary_weights mode = primary_weights::upload_canonical) {
        if (initialized_ || primary_.weights || secondary_.weights ||
            tensor_bytes != k_tensor_bytes || max_tokens < 1 || max_tokens > k_max_batch ||
            tail_rows < 1 || tail_rows >= k_vocab_storage_rows || primary == secondary) {
            return cudaErrorInvalidValue;
        }
        const auto *bytes = static_cast<const std::uint8_t *>(host_tensor);
        if (!validate_layout(bytes, host_grid, k_vocab_storage_rows - tail_rows, reference)) {
            return cudaErrorInvalidValue;
        }
        int previous = -1;
        cudaError_t status = cudaGetDevice(&previous);
        if (status != cudaSuccess) {
            return status;
        }
        leading_rows_ = k_vocab_storage_rows - tail_rows;
        trailing_rows_ = tail_rows;
        max_tokens_ = max_tokens;
        primary_.device = primary;
        secondary_.device = secondary;
        if (mode == primary_weights::upload_canonical) {
            status = upload(primary_, bytes, host_grid, leading_rows_);
        }
        if (status == cudaSuccess) {
            status = upload(secondary_, bytes + std::size_t(leading_rows_) * k_row_bytes,
                            host_grid, trailing_rows_);
        }
        if (status == cudaSuccess) {
            status = pipe_.init(primary, secondary, activation_bytes(max_tokens),
                                max_tokens * row_size(trailing_rows_), allow_peer);
        }
        if (status != cudaSuccess) {
            (void) close();
        }
        const cudaError_t restore = cudaSetDevice(previous);
        initialized_ = status == cudaSuccess && restore == cudaSuccess;
        if (!initialized_ && status == cudaSuccess) {
            (void) close();
        }
        return status == cudaSuccess ? restore : status;
    }

    int leading_rows() const { return leading_rows_; }
    int trailing_rows() const { return trailing_rows_; }
    cudaError_t enable_capture() {
        return initialized_ ? pipe_.enable_capture() : cudaErrorInvalidValue;
    }
    bool supports_stream(cudaStream_t stream,bool capturing) const {
        return initialized_ && pipe_.supports_stream(stream,capturing);
    }

    cudaError_t dispatch(cudaStream_t stream, const float *activation, int tokens,
                         float *logits, std::size_t pitch_bytes) {
        if (!primary_.weights) {
            return cudaErrorInvalidValue;
        }
        return dispatch_with_primary(stream, activation, tokens, logits, pitch_bytes,
            [this, activation, tokens, logits, pitch_bytes](cudaStream_t target) {
                return launch(primary_.weights, leading_rows_, primary_.grid, activation,
                              tokens, logits, pitch_bytes / sizeof(float), target);
            });
    }

    // Use the existing set of optimized primary kernels with externally owned
    // weights. The callback enqueues only the leading vocabulary rows. Activation
    // reuse and logits consumers must follow the primary stream's dependencies.
    template<class PrimaryLaunch>
    cudaError_t dispatch_with_primary(cudaStream_t stream, const float *activation, int tokens,
                                      float *logits, std::size_t pitch_bytes,
                                      PrimaryLaunch primary_launch) {
        if (!initialized_ || !activation || !logits || tokens < 1 || tokens > max_tokens_ ||
            pitch_bytes < row_size(k_vocab_storage_rows) || (pitch_bytes % sizeof(float)) != 0) {
            return cudaErrorInvalidValue;
        }
        return pipe_.dispatch(stream, activation, activation_bytes(tokens), logits + leading_rows_,
                              row_size(trailing_rows_), std::size_t(tokens), pitch_bytes,
                              primary_launch,
            [this, tokens](cudaStream_t remote, const void *input, void *result) {
                return launch(secondary_.weights, trailing_rows_, secondary_.grid,
                              static_cast<const float *>(input), tokens,
                              static_cast<float *>(result), std::size_t(trailing_rows_), remote);
            });
    }

    cudaError_t close() {
        initialized_ = false;
        pipe_.close();
        // Pipe completion precedes releasing weights used by either stream.
        int previous = -1;
        cudaError_t status = cudaGetDevice(&previous);
        status = first_error(status, release(primary_));
        status = first_error(status, release(secondary_));
        if (previous >= 0) {
            status = first_error(status, cudaSetDevice(previous));
        }
        leading_rows_ = trailing_rows_ = max_tokens_ = 0;
        return status;
    }

private:
    struct shard {
        int device = -1;
        std::uint8_t *weights = nullptr;
        std::uint32_t *grid = nullptr;
    };

    static std::size_t activation_bytes(int tokens) { return row_size(tokens * k_input_width); }
    static std::size_t row_size(int values) { return std::size_t(values) * sizeof(float); }

    static cudaError_t first_error(cudaError_t first, cudaError_t second) {
        return first == cudaSuccess ? second : first;
    }

    static cudaError_t upload(shard &s, const std::uint8_t *weights, const std::uint32_t *grid, int rows) {
        cudaError_t status = cudaSetDevice(s.device);
        const std::size_t weight_bytes = std::size_t(rows) * k_row_bytes;
        constexpr std::size_t grid_bytes = k_grid_entries * sizeof(std::uint32_t);
        if (status == cudaSuccess) {
            status = cudaMalloc(reinterpret_cast<void **>(&s.weights), weight_bytes);
        }
        if (status == cudaSuccess) {
            status = cudaMalloc(reinterpret_cast<void **>(&s.grid), grid_bytes);
        }
        if (status == cudaSuccess) {
            status = cudaMemcpy(s.weights, weights, weight_bytes, cudaMemcpyHostToDevice);
        }
        if (status == cudaSuccess) {
            status = cudaMemcpy(s.grid, grid, grid_bytes, cudaMemcpyHostToDevice);
        }
        return status;
    }

    static cudaError_t release(shard &s) {
        if (!s.weights && !s.grid) {
            s.device = -1;
            return cudaSuccess;
        }
        cudaError_t status = cudaSetDevice(s.device);
        if (status == cudaSuccess && s.grid) {
            status = cudaFree(s.grid);
            if (status == cudaSuccess) {
                s.grid = nullptr;
            }
        }
        // Independent releases should be attempted even after a prior error.
        const cudaError_t selected = cudaSetDevice(s.device);
        status = first_error(status, selected);
        if (selected == cudaSuccess && s.weights) {
            const cudaError_t freed = cudaFree(s.weights);
            if (freed == cudaSuccess) {
                s.weights = nullptr;
            }
            status = first_error(status, freed);
        }
        if (!s.weights && !s.grid) {
            s.device = -1;
        }
        return status;
    }

    shard primary_;
    shard secondary_;
    muse_dual::projection pipe_;
    int leading_rows_ = 0;
    int trailing_rows_ = 0;
    int max_tokens_ = 0;
    bool initialized_ = false;
};

} // namespace muse_head
