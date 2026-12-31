#pragma once

#include "../muse-38l-tag.h"

#include <cstdint>

struct ggml_backend_cuda_context;

namespace muse38l {

bool canonical(const ggml_tensor * t, int device);
bool graph_active(const ggml_backend_cuda_context & ctx, const ggml_cgraph * graph);

int dispatch(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i);
void changed();
void release(ggml_backend_cuda_context & ctx);
bool * capture_guard(ggml_backend_cuda_context & ctx);
uint64_t counter(unsigned index);

inline void changed(const ggml_tensor * t) {
    if (tagged(t)) {
        changed();
    }
}

} // namespace muse38l
