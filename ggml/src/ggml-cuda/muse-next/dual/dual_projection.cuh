#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <limits>

namespace muse_dual {

// Owns streams, events, transfer storage and the secondary projection output.
// Serialize host calls and keep both caller streams and the original input,
// weights and output alive through their queued work. The leading projection
// may write any output rows outside the supplied tail.
class projection {
public:
    projection() = default;
    projection(const projection &) = delete;
    projection & operator=(const projection &) = delete;
    ~projection() { close(); }

    cudaError_t init(int primary_device, int secondary_device,
                     std::size_t input_capacity_bytes, std::size_t scratch_capacity_bytes,
                     bool allow_peer) {
        if (primary_ >= 0 || primary_device < 0 || secondary_device < 0 ||
                primary_device == secondary_device || !input_capacity_bytes || !scratch_capacity_bytes) {
            return cudaErrorInvalidValue;
        }
        device_restore restore;
        if (restore.error != cudaSuccess) return restore.error;
        primary_ = primary_device;
        secondary_ = secondary_device;
        input_capacity_ = input_capacity_bytes;
        scratch_capacity_ = scratch_capacity_bytes;
        cudaError_t status = initialize(allow_peer);
        if (status != cudaSuccess) close();
        return status;
    }

    bool direct_peer() const noexcept { return peer_; }

    // Probe capture and instantiation during setup, when no inference capture
    // is active. The probe never launches a graph. Some driver/device pairs
    // only support the eager route, including some peer-copy configurations.
    cudaError_t enable_capture() {
        if (!copy_stream_ || have_completion_ || capture_stream_bound_ ||
            input_capacity_ < sizeof(int) || scratch_capacity_ < 2*sizeof(int))
            return cudaErrorInvalidValue;
        if (capture_enabled_) return cudaSuccess;
        device_restore restore;
        if (restore.error != cudaSuccess) return restore.error;
        cudaError_t status = cudaSetDevice(primary_);
        if (status != cudaSuccess) return status;
        cudaStream_t probe = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        void * memory = nullptr;
        status = cudaMalloc(&memory,4*sizeof(int));
        if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&probe,cudaStreamNonBlocking);
        if (status == cudaSuccess) status = cudaStreamBeginCapture(probe,cudaStreamCaptureModeRelaxed);
        if (status == cudaSuccess) {
            auto * bytes = static_cast<unsigned char *>(memory);
            const auto leading = [](cudaStream_t) { return cudaSuccess; };
            const auto trailing = [](cudaStream_t stream,const void *,void * out) {
                return cudaMemsetAsync(out,0,2*sizeof(int),stream);
            };
            status = enqueue(probe,bytes,sizeof(int),bytes+sizeof(int),sizeof(int),2,
                             2*sizeof(int),leading,trailing,true);
            (void)cudaSetDevice(primary_);
            const cudaError_t end = cudaStreamEndCapture(probe,&graph);
            if (status == cudaSuccess) status = end;
            if (status == cudaSuccess) status = cudaGraphInstantiate(&executable,graph,0);
        }
        if (executable) (void)cudaGraphExecDestroy(executable);
        if (graph) (void)cudaGraphDestroy(graph);
        if (probe) (void)cudaStreamDestroy(probe);
        if (memory) (void)cudaFree(memory);
        if (status != cudaSuccess) (void)cudaGetLastError();
        capture_enabled_ = status == cudaSuccess;
        return status;
    }

    bool supports_stream(cudaStream_t stream,bool capturing) const noexcept {
        return !poisoned_ && (!capturing || capture_enabled_) &&
               (!capture_stream_bound_ || capture_stream_ == stream) &&
               (!capturing || !have_completion_ || last_eager_stream_ == stream);
    }

    // tail points to the first tail row in the first token column.
    // Each secondary output column has tail_bytes useful bytes and starts at
    // tail_bytes * column. The primary output may have a larger column stride.
    // The callbacks enqueue work on the supplied streams and must return CUDA
    // status. Callbacks must not throw or capture the supplied streams.
    template<class PrimaryLaunch, class SecondaryLaunch>
    cudaError_t dispatch(cudaStream_t primary_stream, const void * input, std::size_t input_bytes,
                         void * tail, std::size_t tail_bytes, std::size_t columns,
                         std::size_t destination_stride,
                         PrimaryLaunch && primary_launch, SecondaryLaunch && secondary_launch) {
        if (!copy_stream_ || poisoned_ || !input || !input_bytes || input_bytes > input_capacity_ ||
                !tail || !tail_bytes || !columns || columns > scratch_capacity_ / tail_bytes ||
                destination_stride < tail_bytes ||
                columns - 1 > ((std::numeric_limits<std::size_t>::max)() - tail_bytes) / destination_stride) {
            return cudaErrorInvalidValue;
        }
        device_restore restore;
        if (restore.error != cudaSuccess) return restore.error;
        cudaError_t status = cudaSetDevice(primary_);
        if (status != cudaSuccess) return status;
        cudaStreamCaptureStatus capture;
        status = cudaStreamIsCapturing(primary_stream, &capture);
        if (status != cudaSuccess) return status;
        const bool capturing = capture == cudaStreamCaptureStatusActive;
        if (capture == cudaStreamCaptureStatusInvalidated ||
            !supports_stream(primary_stream,capturing)) return cudaErrorStreamCaptureUnsupported;
        if (capturing && !capture_stream_bound_) {
            // Earlier eager work must precede this capture's first replay.
            // The live integration pins the plan to the graph launch stream.
            capture_stream_ = primary_stream;
            capture_stream_bound_ = true;
        }

        status = enqueue(primary_stream, input, input_bytes, static_cast<unsigned char *>(tail),
                         tail_bytes, columns, destination_stride, primary_launch, secondary_launch,capturing);
        if (status == cudaSuccess && !capturing) last_eager_stream_ = primary_stream;
        if (status != cudaSuccess) {
            // A callback or copy may have succeeded before a later CUDA error.
            // Drain every queue before allowing its memory to be freed.
            poisoned_ = true;
            if (capturing) return status; // Capture owner must abandon the graph.
            (void) cudaSetDevice(secondary_);
            (void) cudaStreamSynchronize(remote_stream_);
            (void) cudaSetDevice(primary_);
            (void) cudaStreamSynchronize(copy_stream_);
            (void) cudaStreamSynchronize(primary_stream);
        }
        return status;
    }

    void close() noexcept {
        if (primary_ < 0) return;
        device_restore restore;
        if (restore.error != cudaSuccess) return;
        (void) cudaSetDevice(primary_);
        // Replay does not call dispatch(). The graph owner must have stopped
        // launching it before close. Wait on the owning device before freeing
        // any scratch pointer embedded in a captured graph.
        if (capture_stream_bound_) (void)cudaDeviceSynchronize();
        if (have_completion_) (void) cudaEventSynchronize(done_);
        if (staged_input_) (void) cudaFreeHost(staged_input_);
        if (staged_output_) (void) cudaFreeHost(staged_output_);
        if (ready_) (void) cudaEventDestroy(ready_);
        if (input_staged_) (void) cudaEventDestroy(input_staged_);
        if (output_join_) (void) cudaEventDestroy(output_join_);
        if (done_) (void) cudaEventDestroy(done_);
        if (copy_stream_) (void) cudaStreamDestroy(copy_stream_);
        (void) cudaSetDevice(secondary_);
        if (tail_ready_) (void) cudaEventDestroy(tail_ready_);
        if (remote_stream_) (void) cudaStreamDestroy(remote_stream_);
        if (remote_input_) (void) cudaFree(remote_input_);
        if (remote_output_) (void) cudaFree(remote_output_);
        primary_ = secondary_ = -1;
        input_capacity_ = scratch_capacity_ = 0;
        copy_stream_ = remote_stream_ = nullptr;
        ready_ = input_staged_ = tail_ready_ = output_join_ = done_ = nullptr;
        remote_input_ = remote_output_ = staged_input_ = staged_output_ = nullptr;
        peer_ = have_completion_ = poisoned_ = false;
        capture_enabled_ = capture_stream_bound_ = false;
        capture_stream_ = last_eager_stream_ = nullptr;
    }

private:
    struct device_restore {
        int device = 0;
        cudaError_t error = cudaGetDevice(&device);
        ~device_restore() { if (error == cudaSuccess) (void) cudaSetDevice(device); }
    };

    // The direct path enables both device directions when supported. It leaves
    // peer access enabled because other code sharing the CUDA context may use it.
    static bool enable_peer(int device, int peer) {
        if (cudaSetDevice(device) != cudaSuccess) return false;
        const auto status = cudaDeviceEnablePeerAccess(peer, 0);
        if (status != cudaSuccess) (void) cudaGetLastError();
        return status == cudaSuccess || status == cudaErrorPeerAccessAlreadyEnabled;
    }

    cudaError_t initialize(bool allow_peer) {
        cudaError_t status;
        int forward = 0, reverse = 0;
        if (allow_peer &&
                cudaDeviceCanAccessPeer(&forward, primary_, secondary_) == cudaSuccess &&
                cudaDeviceCanAccessPeer(&reverse, secondary_, primary_) == cudaSuccess &&
                forward && reverse) {
            peer_ = enable_peer(primary_, secondary_) && enable_peer(secondary_, primary_);
        }
        if ((status = cudaSetDevice(primary_)) != cudaSuccess) return status;
        if ((status = cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking)) != cudaSuccess) return status;
        if ((status = cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming)) != cudaSuccess) return status;
        if ((status = cudaEventCreateWithFlags(&done_, cudaEventDisableTiming)) != cudaSuccess) return status;
        if ((status = cudaEventCreateWithFlags(&output_join_, cudaEventDisableTiming)) != cudaSuccess) return status;
        if (!peer_) {
            if ((status = cudaEventCreateWithFlags(&input_staged_, cudaEventDisableTiming)) != cudaSuccess) return status;
            if ((status = cudaHostAlloc(&staged_input_, input_capacity_, cudaHostAllocPortable)) != cudaSuccess) return status;
            if ((status = cudaHostAlloc(&staged_output_, scratch_capacity_, cudaHostAllocPortable)) != cudaSuccess) return status;
        }
        if ((status = cudaSetDevice(secondary_)) != cudaSuccess) return status;
        if ((status = cudaStreamCreateWithFlags(&remote_stream_, cudaStreamNonBlocking)) != cudaSuccess) return status;
        if ((status = cudaEventCreateWithFlags(&tail_ready_, cudaEventDisableTiming)) != cudaSuccess) return status;
        if ((status = cudaMalloc(&remote_input_, input_capacity_)) != cudaSuccess) return status;
        return cudaMalloc(&remote_output_, scratch_capacity_);
    }

    template<class PrimaryLaunch, class SecondaryLaunch>
    cudaError_t enqueue(cudaStream_t primary_stream, const void * input, std::size_t input_bytes,
                        unsigned char * tail, std::size_t tail_bytes, std::size_t columns,
                        std::size_t destination_stride, PrimaryLaunch & primary_launch,
                        SecondaryLaunch & secondary_launch,bool capturing) {
        cudaError_t status;
        // Join the previous dispatch even when the caller switches streams.
        // An event wait binds to the most recent record at enqueue time.
        if (!capturing && have_completion_ &&
                (status = cudaStreamWaitEvent(primary_stream, done_, 0)) != cudaSuccess) return status;
        if ((status = cudaEventRecord(ready_, primary_stream)) != cudaSuccess) return status;
        if (!peer_) {
            if ((status = cudaStreamWaitEvent(copy_stream_, ready_, 0)) != cudaSuccess) return status;
            if ((status = cudaMemcpyAsync(staged_input_, input, input_bytes, cudaMemcpyDeviceToHost,
                                          copy_stream_)) != cudaSuccess) return status;
            if ((status = cudaEventRecord(input_staged_, copy_stream_)) != cudaSuccess) return status;
        }
        if ((status = primary_launch(primary_stream)) != cudaSuccess) return status;
        if ((status = cudaSetDevice(secondary_)) != cudaSuccess) return status;
        if ((status = cudaStreamWaitEvent(remote_stream_, peer_ ? ready_ : input_staged_, 0)) != cudaSuccess) return status;
        status = peer_ ? cudaMemcpyPeerAsync(remote_input_, secondary_, input, primary_, input_bytes, remote_stream_) :
                        cudaMemcpyAsync(remote_input_, staged_input_, input_bytes, cudaMemcpyHostToDevice, remote_stream_);
        if (status != cudaSuccess) return status;
        if ((status = secondary_launch(remote_stream_, remote_input_, remote_output_)) != cudaSuccess) return status;
        if (!peer_ && (status = cudaMemcpyAsync(staged_output_, remote_output_, tail_bytes * columns,
                                                cudaMemcpyDeviceToHost, remote_stream_)) != cudaSuccess) return status;
        if ((status = cudaEventRecord(tail_ready_, remote_stream_)) != cudaSuccess) return status;
        if ((status = cudaSetDevice(primary_)) != cudaSuccess) return status;
        if ((status = cudaStreamWaitEvent(copy_stream_, tail_ready_, 0)) != cudaSuccess) return status;
        if (peer_) {
            const auto * remote = static_cast<const unsigned char *>(remote_output_);
            for (std::size_t i = 0; i < columns; ++i) {
                status = cudaMemcpyPeerAsync(tail + i * destination_stride, primary_,
                                             remote + i * tail_bytes, secondary_, tail_bytes, copy_stream_);
                if (status != cudaSuccess) return status;
            }
        } else if ((status = cudaMemcpy2DAsync(tail, destination_stride, staged_output_, tail_bytes,
                                               tail_bytes, columns, cudaMemcpyHostToDevice,
                                               copy_stream_)) != cudaSuccess) {
            return status;
        }
        if ((status = cudaEventRecord(output_join_, copy_stream_)) != cudaSuccess) return status;
        if ((status = cudaStreamWaitEvent(primary_stream, output_join_, 0)) != cudaSuccess) return status;
        // All forked streams have rejoined the origin before this point.
        // Keep the eager completion event out of the captured graph.
        if (capturing) return cudaSuccess;
        status = cudaEventRecord(done_, primary_stream);
        if (status == cudaSuccess) have_completion_ = true;
        return status;
    }

    int primary_ = -1;
    int secondary_ = -1;
    std::size_t input_capacity_ = 0;
    std::size_t scratch_capacity_ = 0;
    cudaStream_t copy_stream_ = nullptr;
    cudaStream_t remote_stream_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    cudaEvent_t input_staged_ = nullptr;
    cudaEvent_t tail_ready_ = nullptr;
    cudaEvent_t output_join_ = nullptr;
    cudaEvent_t done_ = nullptr;
    void * remote_input_ = nullptr;
    void * remote_output_ = nullptr;
    void * staged_input_ = nullptr;
    void * staged_output_ = nullptr;
    bool peer_ = false;
    bool have_completion_ = false;
    bool poisoned_ = false;
    bool capture_enabled_ = false;
    bool capture_stream_bound_ = false;
    cudaStream_t capture_stream_ = nullptr;
    cudaStream_t last_eager_stream_ = nullptr;
};
} // namespace muse_dual
