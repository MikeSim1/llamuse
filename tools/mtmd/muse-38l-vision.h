#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdlib>
#include <cstring>

namespace muse38l_vision {

inline bool enabled() {
    const char * value = std::getenv("MUSE_38L_VISION");
    return value && std::strcmp(value, "1") == 0;
}

inline bool is_secondary_gpu(bool use_gpu, ggml_backend_dev_t device) {
    return use_gpu && device &&
           ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
           std::strcmp(ggml_backend_dev_name(device), "CUDA1") == 0;
}

// The scheduler keeps a CPU backend for its required sentinel and host-only transfers.
inline ggml_tensor * prepare_graph(ggml_backend_sched_t sched, ggml_cgraph * graph, ggml_backend_t backend) {
    const int n_nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, node)) {
            return node;
        }
    }
    for (int i = 0; i < n_nodes; ++i) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(graph, i), backend);
    }
    return nullptr;
}

inline ggml_tensor * misplaced_node(ggml_backend_sched_t sched, ggml_cgraph * graph, ggml_backend_t backend) {
    const auto dev = ggml_backend_get_device(backend);
    const bool is_gpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (ggml_backend_sched_get_tensor_backend(sched, node) != backend) {
            return node;
        }
        if (is_gpu && node->buffer) {
            auto buft = ggml_backend_buffer_get_type(node->buffer);
            if (ggml_backend_buft_get_device(buft) != dev || ggml_backend_buft_is_host(buft)) {
                return node;
            }
        }
    }
    return nullptr;
}

} // namespace muse38l_vision
