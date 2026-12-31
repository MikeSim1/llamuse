#pragma once

#include "muse-38g.h"
#include "../muse-38kn.h"
#include "muse-38kn-graph-policy.h"
#include <atomic>

// Included by the CUDA graph evaluator after the VMM pool definition.
namespace muse_graph {

inline bool mixed_write(const ggml_tensor *node) {
    static const bool enabled = muse38g::enabled("MUSE_38G_MIXED");
    return enabled && node->op == GGML_OP_SET_ROWS &&
        node->type == GGML_TYPE_Q4_0 && node->ne[0] == 256;
}

#ifdef MUSE_38G_VMM_CAPTURE
inline bool on_device(const ggml_tensor * tensor, ggml_backend_buffer_type_t buft) {
    return tensor && tensor->data && tensor->buffer && tensor->buffer->buft == buft;
}

inline bool pure(const ggml_tensor *node, ggml_backend_buffer_type_t buft) {
    if (ggml_cuda_is_view_or_noop(node) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return true;
    }
    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_GET_ROWS:
        case GGML_OP_GLU:
        case GGML_OP_MUL:
        case GGML_OP_MUL_MAT:
        case GGML_OP_RMS_NORM:
        case GGML_OP_ROPE:
        case GGML_OP_SCALE:
        case GGML_OP_UNARY:
            break;
        case GGML_OP_SET_ROWS:
            if (mixed_write(node) || node->type != GGML_TYPE_Q8_0) {
                return false;
            }
            break;
        default:
            return false;
    }
    if (!on_device(node, buft)) {
        return false;
    }
    for (const auto *src : node->src) {
        if (src && !on_device(src, buft)) {
            return false;
        }
    }
    return true;
}

inline bool boundary(const ggml_tensor *node) {
    return node->op == GGML_OP_FLASH_ATTN_EXT;
}

// The first graph node can have the same address for several verification
// widths. Keep those four hot shapes apart. All other shapes share a slot.
// The full tensor and pool signature is still required for every replay.
inline int segment_slot(int first, const ggml_tensor * attention) {
    const auto * q = attention->src[0];
    const int64_t rows = q ? q->ne[1] : 0;
    const int shape = rows == 8 || rows == 16 || rows == 24 || rows == 32 ? int(rows / 8) : 0;
    return 5 * first + shape;
}

inline std::vector<int> plan(const ggml_cgraph *graph, ggml_backend_buffer_type_t buft) {
    std::vector<int> end_at(graph->n_nodes, 0);
    if (graph->n_nodes > (INT32_MAX - 4) / 5) return end_at;
    int first = 0;
    int compute = 0;
    bool eligible = true;
    for (int i = 0; i <= graph->n_nodes; ++i) {
        if (i == graph->n_nodes || boundary(graph->nodes[i])) {
            // Leave the final logits and sampler region eager.
            if (i < graph->n_nodes && eligible && compute >= 2 && i - first <= 128) {
                end_at[first] = i;
            }
            first = i + 1;
            compute = 0;
            eligible = true;
        } else {
            eligible = eligible && pure(graph->nodes[i], buft);
            compute += !ggml_cuda_is_view_or_noop(graph->nodes[i]) &&
                       (graph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE);
        }
    }
    return end_at;
}

// Only target verification gets this cache. A short draft can also have
// eight rows, but it does not have the target FFN dimensions.
inline int verification_width(const ggml_cgraph * graph) {
    if (!muse38kn::enabled(6) || graph->n_nodes < 512 || !muse_38f::enabled()) return 0;
    int rows = 0;
    bool target = false;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            const auto * q = node->src[0];
            if (!q || !muse38kn_graph::verify_width(int(q->ne[1])) || (rows && rows != q->ne[1])) return 0;
            rows = int(q->ne[1]);
        } else if (!target && node->op == GGML_OP_MUL_MAT && node->src[0]) {
            const auto * w = node->src[0];
            target = w->ne[0] == 6656 && w->ne[1] == 19968 && muse_38f::target(w);
        }
        if (rows && target) return rows;
    }
    return 0;
}

inline muse38kn_graph::op classify(const ggml_tensor * node, ggml_backend_buffer_type_t buft,
                                    int device, int rows) {
    using muse38kn_graph::op;
    if (ggml_cuda_is_view_or_noop(node) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return op::passive;
    }
    if (node->op == GGML_OP_MUL_MAT && node->src[0] &&
            std::strcmp(node->src[0]->name, "output.weight") == 0) {
        return op::terminal;
    }
    if (node->op != GGML_OP_FLASH_ATTN_EXT && node->op != GGML_OP_SET_ROWS) {
        return pure(node, buft) ? op::compute : op::eager;
    }
    if (!on_device(node, buft) || (node->view_src && !on_device(node->view_src, buft))) {
        return op::eager;
    }
    for (const auto * src : node->src) {
        if (src && (!on_device(src, buft) || (src->view_src && !on_device(src->view_src, buft)))) {
            return op::eager;
        }
    }
    if (node->op == GGML_OP_SET_ROWS) {
        // The mapped K/V write hooks must retain their eager side effects.
        return (!mixed_write(node) && (node->type == GGML_TYPE_Q4_0 || node->type == GGML_TYPE_Q8_0))
            ? op::compute : op::eager;
    }
    return ggml_cuda_muse_38kn_resident_attention(device, rows, node) ? op::attention : op::eager;
}

inline void describe(std::vector<uintptr_t> &signature, const ggml_tensor *t) {
    signature.push_back(reinterpret_cast<uintptr_t>(t));
    if (!t) {
        return;
    }
    signature.push_back(reinterpret_cast<uintptr_t>(t->data));
    signature.push_back(reinterpret_cast<uintptr_t>(t->buffer));
    signature.push_back(reinterpret_cast<uintptr_t>(t->extra));
    signature.push_back(reinterpret_cast<uintptr_t>(t->view_src));
    signature.push_back(t->view_offs);
    signature.push_back(t->type);
    signature.push_back(t->op);
    signature.push_back(t->flags);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        signature.push_back(t->ne[i]);
        signature.push_back(t->nb[i]);
    }
    for (int i = 0; i < GGML_MAX_NAME; i += sizeof(uintptr_t)) {
        uintptr_t word = 0;
        const size_t size = std::min(sizeof(word), size_t(GGML_MAX_NAME - i));
        std::memcpy(&word, t->name + i, size);
        signature.push_back(word);
    }
}

inline std::vector<uintptr_t> describe_range(const ggml_cgraph *graph, int first, int end,
                                             const ggml_cuda_pool_vmm &pool, cudaStream_t stream) {
    std::vector<uintptr_t> signature = {pool.pool_addr, pool.pool_size, reinterpret_cast<uintptr_t>(stream)};
    signature.reserve(96 * (end - first));
    for (int i = first; i < end; ++i) {
        const auto *node = graph->nodes[i];
        describe(signature, node);
        signature.push_back(ggml_node_get_use_count(graph, i));
        for (int32_t param : node->op_params) {
            signature.push_back(static_cast<uint32_t>(param));
        }
        for (const auto *src : node->src) {
            describe(signature, src);
        }
    }
    return signature;
}

inline void release_capture_lock() {
    const std::lock_guard<std::mutex> lock(ggml_cuda_lock);
    if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
        ggml_cuda_lock_cv.notify_all();
    }
}

inline bool begin_capture(cudaStream_t stream) {
    {
        const std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    const auto err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
        release_capture_lock();
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

inline bool finish_capture(muse_38g_graph_segment &segment, cudaStream_t stream) {
    cudaGraph_t captured = nullptr;
    auto err = cudaStreamEndCapture(stream, &captured);
    if (err == cudaSuccess && captured) {
        err = cudaGraphInstantiate(&segment.exec, captured, nullptr, nullptr, 0);
    }
    if (captured) {
        CUDA_CHECK(cudaGraphDestroy(captured));
    }
    if (err != cudaSuccess || !segment.exec) {
        segment.reset();
        segment.capture_failed = true;
        release_capture_lock();
        (void) cudaGetLastError();
        GGML_LOG_WARN("Muse 38g CUDA segment capture failed (%s), using eager execution\n", cudaGetErrorString(err));
        return false;
    }
    CUDA_CHECK(cudaGraphLaunch(segment.exec, stream));
    release_capture_lock();
    static const bool logged = [] {
        GGML_LOG_INFO("Muse 38g CUDA segment capture active\n");
        return true;
    }();
    (void) logged;
    return true;
}

inline void abandon_capture(muse_38g_graph_segment &segment, cudaStream_t stream) {
    cudaGraph_t captured = nullptr;
    const auto err = cudaStreamEndCapture(stream, &captured);
    if (captured) {
        CUDA_CHECK(cudaGraphDestroy(captured));
    }
    segment.capture_failed = true;
    release_capture_lock();
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

inline void log_resident_replay(int rows) {
    static std::atomic<unsigned> seen{0};
    const unsigned bit = rows == 8 ? 1 : 2;
    if (!(seen.load(std::memory_order_relaxed) & bit) &&
            !(seen.fetch_or(bit, std::memory_order_relaxed) & bit)) {
        GGML_LOG_INFO("Muse 38k-next CUDA segment replay with resident KV attention, width=%d\n", rows);
    }
}

inline void log_replay() {
    static const bool logged = [] {
        GGML_LOG_INFO("Muse 38g CUDA segment replay active\n");
        return true;
    }();
    (void) logged;
}

#endif
} // namespace muse_graph
