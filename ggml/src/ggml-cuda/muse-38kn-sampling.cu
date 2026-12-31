#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "muse-38kn-sampling-proc.h"
#include "ggml-backend-impl.h"
#include "../muse-38kn.h"
#include "../muse-38kn-sampling-wire.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "muse-38kn-sampling-kernel.cuh"
#include <atomic>
#include <cstring>

namespace muse38kn_sampling {
namespace {

struct workspace {
    plan * control = nullptr;
    plan * upload = nullptr;
    rank_key * scratch = nullptr;
    size_t capacity = 0;
    int32_t * rows = nullptr;
    receipt * device = nullptr;
    receipt * host = nullptr;
    cudaEvent_t ready = nullptr;

    bool reserve(size_t keys) {
        if (!control && cudaMalloc(&control, sizeof(plan)) != cudaSuccess) return false;
        if (!upload && cudaMallocHost(&upload, sizeof(plan)) != cudaSuccess) return false;
        if (!rows && cudaMalloc(&rows, 2 * max_rows * sizeof(int32_t)) != cudaSuccess) return false;
        if (!device && cudaMalloc(&device, sizeof(receipt)) != cudaSuccess) return false;
        if (!host && cudaMallocHost(&host, sizeof(receipt)) != cudaSuccess) return false;
        if (!ready && cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) != cudaSuccess) return false;
        if (capacity >= keys) return true;
        if (scratch) {
            CUDA_CHECK(cudaFree(scratch));
            scratch = nullptr;
            capacity = 0;
        }
        if (cudaMalloc(&scratch, 2 * keys * sizeof(rank_key)) != cudaSuccess) return false;
        capacity = keys;
        return true;
    }

    ~workspace() {
        if (!control && !upload && !scratch && !rows && !device && !host && !ready) return;
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(0) != cudaSuccess) return;
        if (ready) {
            (void) cudaEventSynchronize(ready);
            (void) cudaEventDestroy(ready);
        }
        if (control) (void) cudaFree(control);
        if (upload) (void) cudaFreeHost(upload);
        if (scratch) (void) cudaFree(scratch);
        if (rows) (void) cudaFree(rows);
        if (device) (void) cudaFree(device);
        if (host) (void) cudaFreeHost(host);
        (void) cudaSetDevice(previous);
    }
};

struct state {
    workspace mem;
    plan request{};
    const void * owner = nullptr;
    uint64_t ticket = 0;
    bool submitted = false;
};

thread_local state active;

uint64_t begin(const void * owner, const plan * request) {
    if (!owner || !request || active.owner || !valid_plan(*request) ||
            !muse38kn::enabled(request->feature)) return 0;
    if (active.submitted) CUDA_CHECK(cudaEventSynchronize(active.mem.ready));

    static std::atomic<uint64_t> ticket{1};
    do {
        active.ticket = ticket.fetch_add(1, std::memory_order_relaxed);
    } while (!active.ticket);
    active.owner = owner;
    active.request = *request;
    active.submitted = false;
    return active.ticket;
}

void end(uint64_t ticket) {
    if (active.ticket == ticket) active.owner = nullptr;
}

bool read(uint64_t ticket, receipt * result) {
    if (!result || ticket != active.ticket || active.owner || !active.submitted) return false;
    CUDA_CHECK(cudaEventSynchronize(active.mem.ready));
    active.submitted = false;
    *result = *active.mem.host;
    return valid_receipt(active.request, *result);
}

bool submit(const void * owner, ggml_backend_t backend, const ggml_tensor * logits) {
    if (!active.owner || owner != active.owner || active.submitted || !backend || !logits ||
            !ggml_backend_is_cuda(backend) || !logits->data || logits->type != GGML_TYPE_F32 ||
            std::strcmp(logits->name, "result_output") || !(logits->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(logits) || logits->ne[0] != active.request.vocab ||
            logits->ne[1] != active.request.width || logits->ne[2] != 1 || logits->ne[3] != 1) return false;

    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    const auto * buffer = logits->view_src ? logits->view_src->buffer : logits->buffer;
    if (ctx.device != 0 || !buffer || buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) return false;
    ggml_cuda_set_device(ctx.device);
    const auto stream = ctx.stream();
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capturing));
    if (capturing != cudaStreamCaptureStatusNone) return false;

    auto & mem = active.mem;
    if (!mem.reserve(work_keys(active.request))) {
        (void) cudaGetLastError();
        return false;
    }
    *mem.upload = active.request;
    CUDA_CHECK(cudaMemcpyAsync(mem.control, mem.upload, sizeof(plan), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(launch(active.request, mem.control, static_cast<const float *>(logits->data), logits->nb[1] / sizeof(float),
            mem.scratch, mem.scratch + mem.capacity, mem.rows, mem.device, stream));
    CUDA_CHECK(cudaMemcpyAsync(mem.host, mem.device, sizeof(receipt), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(mem.ready, stream));
    active.submitted = true;
    return true;
}

} // namespace
} // namespace muse38kn_sampling

#endif

void * ggml_cuda_muse38kn_sampling_proc(const char * name) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    using namespace muse38kn_sampling;
    if (!std::strcmp(name, "muse38kn_sample_begin_v1")) return reinterpret_cast<void *>(muse38kn_sampling::begin);
    if (!std::strcmp(name, "muse38kn_sample_end_v1")) return reinterpret_cast<void *>(muse38kn_sampling::end);
    if (!std::strcmp(name, "muse38kn_sample_get_v1")) return reinterpret_cast<void *>(muse38kn_sampling::read);
    if (!std::strcmp(name, "muse38kn_sample_submit_v1")) return reinterpret_cast<void *>(muse38kn_sampling::submit);
#else
    (void) name;
#endif
    return nullptr;
}
