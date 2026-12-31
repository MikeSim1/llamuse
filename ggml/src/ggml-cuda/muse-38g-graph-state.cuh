#pragma once

#include <cstdint>
#include <vector>

#if (defined(__cpp_exceptions) || defined(_CPPUNWIND)) && defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define MUSE_38G_VMM_CAPTURE
struct muse_38g_capture_growth {};
#endif

struct muse_38g_graph_segment {
    int end = 0;
    uint64_t graph_uid = 0;
    bool warmed = false;
    bool capture_failed = false;
    std::vector<uintptr_t> signature;
    cudaGraphExec_t exec = nullptr;

    muse_38g_graph_segment() = default;
    muse_38g_graph_segment(const muse_38g_graph_segment &) = delete;
    muse_38g_graph_segment &operator=(const muse_38g_graph_segment &) = delete;

    ~muse_38g_graph_segment() {
        reset();
    }

    void reset() {
        if (exec) {
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            exec = nullptr;
        }
    }
};
