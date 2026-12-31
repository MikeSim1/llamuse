#pragma once

#include "burst.cuh"
#include "muse-38kn.h"
#include <vector>

#ifdef MUSE_38KN_BURST_GRAPH
namespace muse38kn_burst {

struct history_upload {
    muse38kn_rounds::session plan;
    muse38kn_rounds::receipt result;
};

static_assert(offsetof(history_upload, result) == offsetof(muse38kn_rounds::table, result));

struct history_resources {
    muse38kn_rounds::table * device = nullptr;
    muse38kn_rounds::receipt * host = nullptr;
    history_upload * upload = nullptr;
    cudaEvent_t uploaded = nullptr;
    uint64_t request = 0;
    bool queued = false;
    bool unavailable = false;

    bool allocate() {
        if (unavailable) return false;
        if (uploaded) return true;
        if (cudaMalloc(reinterpret_cast<void **>(&device), sizeof(*device)) == cudaSuccess &&
                cudaMallocHost(reinterpret_cast<void **>(&host), sizeof(*host)) == cudaSuccess &&
                cudaMallocHost(reinterpret_cast<void **>(&upload), sizeof(*upload)) == cudaSuccess &&
                cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming) == cudaSuccess) return true;
        (void) cudaGetLastError();
        unavailable = true;
        release();
        return false;
    }

    void release() {
        if (queued && uploaded) (void) cudaEventSynchronize(uploaded);
        if (uploaded) (void) cudaEventDestroy(uploaded);
        if (device) (void) cudaFree(device);
        if (host) (void) cudaFreeHost(host);
        if (upload) (void) cudaFreeHost(upload);
        device = nullptr;
        host = nullptr;
        upload = nullptr;
        uploaded = nullptr;
    }

    muse38kn_rounds::table * start(const muse38kn_rounds::session & session, cudaStream_t stream) {
        if (!allocate()) return nullptr;
        // Never overwrite the pinned upload from an earlier in-flight launch.
        if (queued && cudaEventQuery(uploaded) != cudaSuccess) return nullptr;
        upload->plan = session;
        upload->result = {};
        upload->result.request = session.request;
        for (int32_t & i : upload->result.source) i = -1;
        for (int i = 0; i < session.total; ++i) upload->result.inputs[i] = session.inputs[i];
        for (int i = session.total; i < max_rows; ++i) upload->result.inputs[i] = -1;
        if (session.request != request &&
                cudaMemsetAsync(device->tags, -1, sizeof(device->tags), stream) != cudaSuccess) {
            request = 0;
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMemcpyAsync(&device->plan, upload, offsetof(muse38kn_rounds::table, tags),
                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            request = 0;
            (void) cudaGetLastError();
            return nullptr;
        }
        // A failed event must not strand a live read of the pinned upload.
        if (cudaEventRecord(uploaded, stream) != cudaSuccess) {
            (void) cudaStreamSynchronize(stream);
            (void) cudaGetLastError();
            unavailable = true;
            return nullptr;
        }
        queued = true;
        request = session.request;
        return device;
    }
};

struct backend_state {
    gate * device = nullptr;
    gate * host = nullptr;
    muse_verify::winner * partial = nullptr;
    cudaEvent_t complete = nullptr;
    ggml_backend_cuda_context * owner = nullptr;
    const ggml_tensor * scored = nullptr;
    const void * scored_data = nullptr;
    bool ready = false;
    bool unavailable = false;
    int total = 0;
    int next_offset = 0;
    history_resources history;
    muse38kn_rounds::table * active_history = nullptr;
    bool history_ready = false;

    void release() {
        if (complete) {
            cudaEventSynchronize(complete);
            cudaEventDestroy(complete);
            complete = nullptr;
        }
        if (host) cudaFreeHost(host);
        if (device) cudaFree(device);
        if (partial) cudaFree(partial);
        history.release();
        host = nullptr;
        device = nullptr;
        partial = nullptr;
    }

    ~backend_state() {
        int saved = 0;
        if (device && cudaGetDevice(&saved) == cudaSuccess && cudaSetDevice(0) == cudaSuccess) {
            release();
            cudaSetDevice(saved);
        }
    }

    bool allocate() {
        if (complete) return true;
        if (unavailable) return false;
        if (cudaMalloc(reinterpret_cast<void **>(&device), sizeof(gate)) == cudaSuccess &&
                cudaMallocHost(reinterpret_cast<void **>(&host), sizeof(gate)) == cudaSuccess &&
                cudaMalloc(reinterpret_cast<void **>(&partial), sizeof(muse_verify::winner)*rows*muse_verify::partitions) == cudaSuccess &&
                cudaEventCreateWithFlags(&complete, cudaEventDisableTiming) == cudaSuccess) {
            return true;
        }
        (void) cudaGetLastError();
        release();
        unavailable = true;
        return false;
    }
};

inline thread_local backend_state state;

inline void reset_round() {
    state.owner = nullptr;
    state.ready = false;
    state.scored = nullptr;
    state.scored_data = nullptr;
    state.total = 0;
    state.next_offset = 0;
    state.active_history = nullptr;
    state.history_ready = false;
}

inline bool valid_history(const choices & options) {
    const auto & plan = *options.history;
    if (!plan.request || !width_ok(plan.total) || plan.total != options.total ||
            plan.size < muse38kn_rounds::match || plan.size > muse38kn_rounds::history_size) return false;
    for (int i = 0; i < plan.size; ++i) {
        if (plan.history[i] < -1 || plan.history[i] >= muse38kn_rounds::vocabulary) return false;
    }
    for (int i = 0; i < plan.total; ++i) {
        if (plan.inputs[i] < 0 || plan.inputs[i] >= muse38kn_rounds::vocabulary) return false;
    }
    for (int i = 0; i < rows; ++i) {
        if (plan.inputs[i + 1] != options.next[i]) return false;
    }
    return true;
}

inline bool arm_forward(ggml_backend_t backend, const ggml_tensor * output, const choices * options) {
    if (options && !options->offset) reset_round();
    auto * previous = state.owner;
    state.owner = nullptr;
    if (!backend || !ggml_backend_is_cuda(backend) || !output || !output->data || !options ||
            !width_ok(options->total) || options->offset < 0 || options->offset % rows ||
            options->offset > options->total - 2*rows ||
            output->type != GGML_TYPE_F32 || output->ne[0] != muse_verify::vocabulary ||
            output->ne[1] != rows || output->ne[2] != 1 || output->ne[3] != 1 ||
            !ggml_is_contiguous(output) || options->n_suppressed < 0 || options->n_suppressed > max_suppressed) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    if (options->offset && (previous != &ctx || options->offset != state.next_offset ||
            options->total != state.total)) return false;
    auto * buffer = output->view_src ? output->view_src->buffer : output->buffer;
    if (ctx.device != 0 || !buffer || buffer->buft != ggml_backend_cuda_buffer_type(0) ||
            ggml_cuda_info().devices[0].cc != GGML_CUDA_CC_AMPERE_GA10X) return false;

    ggml_cuda_set_device(ctx.device);
    auto stream = ctx.stream();
    cudaStreamCaptureStatus capture{};
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone ||
            !state.allocate()) return false;
    if (!options->offset && options->history && muse38kn::enabled(5) && muse38kn::enabled(36) &&
            valid_history(*options)) {
        state.active_history = state.history.start(*options->history, stream);
    }
    if (muse38kn::enabled(36)) {
        const auto * scores = static_cast<const float *>(output->data);
        reduce_stage<<<dim3(muse_verify::partitions, rows), muse_verify::threads, 0, stream>>>(
                scores, output->nb[1]/sizeof(float), options->offset, state.device, state.partial);
        if (cudaGetLastError() != cudaSuccess) return false;
        auto wire = *options;
        wire.history = nullptr;
        decide<<<1, 32, 0, stream>>>(state.partial, wire, state.device, state.active_history);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    state.owner = &ctx;
    state.scored = output;
    state.scored_data = output->data;
    state.total = options->total;
    state.next_offset = options->offset + rows;
    return true;
}

inline bool resident_kv(const ggml_tensor * node, ggml_backend_buffer_type_t native) {
    for (int i = 1; i <= 2; ++i) {
        const auto * tensor = node->src[i];
        const auto * base = tensor && tensor->view_src ? tensor->view_src : tensor;
        if (!base || !base->buffer || base->buffer->buft != native) return false;
    }
    return true;
}

inline bool requires_eager(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    if (state.owner != &ctx) return false;
    const auto native = ggml_backend_cuda_buffer_type(ctx.device);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (node->op == GGML_OP_FLASH_ATTN_EXT && !resident_kv(node, native)) return true;
    }
    return false;
}

inline gate * eligible(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    if (state.owner != &ctx) return nullptr;
    const auto native = ggml_backend_cuda_buffer_type(ctx.device);
    bool output = false;
    int attention_layers = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) && std::strcmp(node->name, "result_output") == 0 &&
                node->ne[0] == muse_verify::vocabulary && node->ne[1] == rows) output = true;
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            if (!resident_kv(node, native) || !node->src[0] ||
                    node->src[0]->ne[0] != 128 || node->src[0]->ne[1] != rows) return nullptr;
            ++attention_layers;
        }
    }
    // A partial CUDA split cannot stand in for the second target forward.
    return output && attention_layers == 52 ? state.device : nullptr;
}

inline float * renewal_ingress(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    if (state.owner != &ctx) return nullptr;
    constexpr const char prefix[] = "CUDA0#embd#";
    const auto native = ggml_backend_cuda_buffer_type(ctx.device);
    const ggml_tensor * input = nullptr;
    int norm_index = -1;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (std::strcmp(node->name, "embd_norm") != 0) continue;
        if (input || node->op != GGML_OP_RMS_NORM || node->view_src || !node->src[0]) return nullptr;
        input = node->src[0];
        norm_index = i;
    }
    if (!input || input->op != GGML_OP_NONE || input->view_src || input->view_offs ||
            !input->buffer || input->buffer->buft != native || !input->data ||
            input->type != GGML_TYPE_F32 || input->ne[0] != muse38kn_rounds::width ||
            input->ne[1] != rows || input->ne[2] != 1 || input->ne[3] != 1 ||
            !ggml_is_contiguous(input) || std::strncmp(input->name, prefix, sizeof(prefix) - 1) != 0) return nullptr;
    const char * suffix = input->name + sizeof(prefix) - 1;
    if (!*suffix) return nullptr;
    for (const char * p = suffix; *p; ++p) if (*p < '0' || *p > '9') return nullptr;
    for (const auto * source : input->src) if (source) return nullptr;

    const auto base = reinterpret_cast<uintptr_t>(input->data);
    const auto bytes = ggml_nbytes(input);
    const auto aliases = [input, base, bytes](const ggml_tensor * tensor) {
        if (!tensor || tensor == input || !tensor->data) return false;
        const auto other = reinterpret_cast<uintptr_t>(tensor->data);
        return other >= base ? other - base < bytes : base - other < ggml_nbytes(tensor);
    };
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (aliases(graph->leafs[i])) return nullptr;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (node == input || (i < norm_index && aliases(node))) return nullptr;
        for (const auto * src : node->src) {
            if (src != input && src && (src->op == GGML_OP_NONE || src->flags & GGML_TENSOR_FLAG_INPUT) &&
                    aliases(src)) return nullptr;
        }
    }
    return static_cast<float *>(input->data);
}

inline void finish(cudaStream_t stream) {
    static const bool reported = [] {
        GGML_LOG_INFO("Muse 38k-next copy continuation graph active\n");
        return true;
    }();
    (void) reported;
    if (!muse38kn::enabled(36)) return;
    CUDA_CHECK(cudaMemcpyAsync(state.host, state.device, sizeof(gate), cudaMemcpyDeviceToHost, stream));
    if (state.active_history) {
        CUDA_CHECK(cudaMemcpyAsync(state.history.host, &state.active_history->result,
                    sizeof(muse38kn_rounds::receipt), cudaMemcpyDeviceToHost, stream));
        state.history_ready = true;
    }
    CUDA_CHECK(cudaEventRecord(state.complete, stream));
    state.ready = true;
}

inline int result_rows() {
    if (!state.ready) return state.total;
    CUDA_CHECK(cudaEventSynchronize(state.complete));
    const int first = state.host->first_skipped;
    GGML_ASSERT(!first || (first >= rows && first < state.total && first % rows == 0));
    if (first && muse38kn::validate()) {
        GGML_LOG_INFO("Muse 38k-next continuation skipped after %d evaluated rows out of %d\n", first, state.total);
    }
    return first ? first : state.total;
}

inline bool result_rounds(muse38kn_rounds::receipt * out) {
    if (!out || !state.history_ready) return false;
    CUDA_CHECK(cudaEventSynchronize(state.complete));
    const uint32_t allowed = ((1u << (state.total / rows)) - 1u) & ~1u;
    GGML_ASSERT(!(state.history.host->changed & ~allowed));
    *out = *state.history.host;
    return true;
}

} // namespace muse38kn_burst
#endif
#include "greedy-rows.cuh"
