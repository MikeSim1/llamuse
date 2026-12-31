#pragma once

#include "muse-38kn-tune-policy.h"
#include "../muse-38kn.h"

namespace muse38kn::tune {

inline bool live_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("MUSE_38KN_LIVE_TUNE");
        return value && std::strcmp(value, "1") == 0 && muse38kn::enabled(3);
    }();
    return enabled;
}

inline std::uint64_t live_key(shape key, ggml_type type, bool native, bool vector) {
    // shape_index encodes K/M. Keep exact N even where variants share a grid.
    const int index = shape_index(key);
    if (index < 0) return 0;
    const unsigned layout = unsigned(native) + 2*unsigned(vector);
    return 1 + ((std::uint64_t(type)*4 + layout)*4 + (key.panels - 1))*256*12
        + (key.n - 1)*12 + index;
}

// One outstanding measurement per CUDA worker. Inference continues on the
// resource-selected route while the GPU has other work queued.
class live_tuner {
public:
    live_tuner() = default;
    live_tuner(const live_tuner &) = delete;
    live_tuner & operator=(const live_tuner &) = delete;
    ~live_tuner() {
        if (end_) (void) cudaEventDestroy(end_);
        if (start_) (void) cudaEventDestroy(start_);
    }

    live_trial::result begin(int device, std::uint64_t key, route resource, unsigned legal, cudaStream_t stream) {
        if (disabled_ || !key || !legal || !(legal & (legal - 1)) ||
                (device_ >= 0 && device != device_)) return {resource, false};
        cudaStreamCaptureStatus capture;
        if (!timing_ok(cudaStreamIsCapturing(stream, &capture)) || capture != cudaStreamCaptureStatusNone) {
            return {resource, false};
        }
        if (!collect()) return {resource, false};

        auto * slot = get(key);
        if (!slot) return {resource, false};
        auto decision = slot->trial.next(resource, legal);
        if (!decision.sample) return decision;
        if (!start_) {
            device_ = device;
            if (!timing_ok(cudaEventCreateWithFlags(&start_, cudaEventDefault)) ||
                    !timing_ok(cudaEventCreateWithFlags(&end_, cudaEventDefault))) {
                return {resource, false};
            }
        }
        if (!timing_ok(cudaEventRecord(start_, stream))) return {resource, false};
        pending_slot_ = slot;
        pending_route_ = decision.path;
        return decision;
    }

    void finish(cudaStream_t stream) {
        if (!pending_slot_) return;
        CUDA_CHECK(cudaGetLastError());
        if (!timing_ok(cudaEventRecord(end_, stream))) pending_slot_ = nullptr;
    }

private:
    // Never evict. A completed shape cannot keep consuming measurement budget.
    struct cell {
        std::uint64_t key = 0;
        live_trial trial;
    };
    std::array<cell,128> choices_{};
    cudaEvent_t start_ = nullptr;
    cudaEvent_t end_ = nullptr;
    cell * pending_slot_ = nullptr;
    route pending_route_ = route::parent;
    bool disabled_ = false;
    int device_ = -1;

    cell * get(std::uint64_t key) {
        const std::size_t h = (key*UINT64_C(11400714819323198485)) >> 57;
        for (std::size_t i = 0; i < choices_.size(); ++i) {
            auto & slot = choices_[(h + i) % choices_.size()];
            if (slot.key == key) return &slot;
            if (!slot.key) {
                slot.key = key;
                return &slot;
            }
        }
        return nullptr;
    }

    bool collect() {
        if (!pending_slot_) return true;
        const auto status = cudaEventQuery(end_);
        if (status == cudaErrorNotReady) {
            if (cudaPeekAtLastError() == status) (void) cudaGetLastError();
            return false;
        }
        if (!timing_ok(status)) return false;

        float ms = 0.0f;
        if (!timing_ok(cudaEventElapsedTime(&ms, start_, end_))) return false;
        pending_slot_->trial.observe(pending_route_, ms);
        pending_slot_ = nullptr;
        return true;
    }

    bool timing_ok(cudaError_t status) {
        if (status == cudaSuccess) return true;
        switch (status) {
            case cudaErrorMemoryAllocation:
            case cudaErrorNotSupported:
            case cudaErrorInvalidResourceHandle:
            case cudaErrorStreamCaptureUnsupported:
                if (cudaPeekAtLastError() == status) (void) cudaGetLastError();
                disabled_ = true;
                pending_slot_ = nullptr;
                return false;
            default:
                CUDA_CHECK(status);
                return false;
        }
    }
};

inline live_tuner & thread_tuner() {
    static thread_local live_tuner tuner;
    return tuner;
}

} // namespace muse38kn::tune
