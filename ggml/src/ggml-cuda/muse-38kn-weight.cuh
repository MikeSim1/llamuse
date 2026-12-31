#pragma once

#include "../muse-38kn.h"
#include "muse-38f-dispatch.cuh"
#include "muse-38kn-weight-layout.h"

namespace muse38kn_weight {

inline unsigned char marker;

inline bool live(const ggml_tensor * w) {
    return w && w->extra == &marker;
}

inline bool supported_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

inline layout tensor_layout(const ggml_tensor * w) {
    const int block = int(ggml_blck_size(w->type));
    return make(int(w->ne[1]), int(w->ne[0])/256, int(ggml_type_size(w->type))*(256/block));
}

inline bool mark(ggml_tensor * w, int device) {
    if (!muse38kn::enabled(1) || !muse_38f::enabled() || device != 0 || w->view_src || w->extra ||
        w->op != GGML_OP_NONE || (w->flags & GGML_TENSOR_FLAG_PARAM) || !ggml_is_contiguous(w) ||
        !supported_type(w->type) || !muse_38f::target(w) || !muse_38f::allowed(w->type) ||
        // The shared vocabulary projection has additional consumers and stays canonical.
        w->ne[1] == 202048) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc != GGML_CUDA_CC_AMPERE_GA10X || info.warp_size != 32 ||
        ggml_cuda_highest_compiled_arch(info.cc) != GGML_CUDA_CC_AMPERE_GA10X) {
        return false;
    }
    const auto map = tensor_layout(w);
    if (!map.valid() || map.bytes() != ggml_nbytes(w) || (uintptr_t(w->data) & 15u)) {
        return false;
    }
    w->extra = &marker;
    return true;
}

inline bool mmq_eligible(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y) {
    return live(w) && x && y && ggml_is_matrix(x) && ggml_is_matrix(y) &&
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16) && y->type == GGML_TYPE_F32 &&
        ggml_get_op_params_i32(y, 1) == GGML_HINT_NONE &&
        x->ne[0] == w->ne[0] && y->ne[0] == w->ne[1] && x->ne[1] == y->ne[1] &&
        x->nb[0] == ggml_type_size(x->type) && y->nb[0] == sizeof(float) && !y->src[2];
}

} // namespace muse38kn_weight
