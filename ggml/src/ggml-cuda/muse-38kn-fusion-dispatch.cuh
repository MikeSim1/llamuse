#pragma once

#include "../muse-38kn.h"

namespace muse38kn {

static inline bool fuse_ffn_swiglu(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int idx) {
    if (!enabled(7) || idx < 0 || idx + 2 >= graph->n_nodes ||
        !ggml_can_fuse_subgraph(graph, idx, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU}, {idx + 2})) {
        return false;
    }
    auto * first = graph->nodes[idx];
    auto * second = graph->nodes[idx + 1];
    auto * glu = graph->nodes[idx + 2];
    auto * gate = glu->src[0];
    auto * up = glu->src[1];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        !((gate == first && up == second) || (up == first && gate == second)) ||
        ggml_cuda_internal_async_reads(ctx, second) || ggml_cuda_internal_async_reads(ctx, glu)) {
        return false;
    }
    return muse_hook::packed_swiglu(ctx, gate, up, glu, muse_hook::mode(gate->src[0]), muse_hook::mode(up->src[0]));
}

} // namespace muse38kn
