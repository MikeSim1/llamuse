#pragma once

#include "ggml-backend.h"
#include "ggml-impl.h"

#include <cstdint>
#include <cstring>

namespace muse38l {

struct match {
    const ggml_tensor * input = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up = nullptr;
    const ggml_tensor * down = nullptr;
    ggml_tensor * out = nullptr;
    int skip = 0;
};

namespace match_detail {

constexpr int hidden = 6656;
constexpr int intermediate = 19968;
constexpr int attention = 4096;

enum class projection { other, gate, up, down, q, attn_gate, attn_output };

struct weight_id {
    projection role = projection::other;
    int layer = -1;
};

inline bool projection_format(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

inline weight_id identify(const ggml_tensor * w, bool target_arch) {
    if (!w || w->op != GGML_OP_NONE || w->view_src ||
        (w->flags & GGML_TENSOR_FLAG_PARAM) || !projection_format(w->type) ||
        w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        std::strncmp(w->name, "blk.", 4) != 0) {
        return {};
    }

    const char * suffix = w->name + 4;
    if (*suffix < '0' || *suffix > '9') {
        return {};
    }
    int layer = *suffix++ - '0';
    if (layer != 0 && *suffix >= '0' && *suffix <= '9') {
        layer = 10*layer + (*suffix++ - '0');
    }
    // The first five layer names and shapes overlap the draft. They need target identity.
    if (layer >= 52 || (layer < 5 && !target_arch) || *suffix != '.') {
        return {};
    }

    projection role = projection::other;
    const int64_t k = w->ne[0];
    const int64_t m = w->ne[1];
    if (k == hidden && m == intermediate) {
        if (std::strcmp(suffix, ".ffn_gate.weight") == 0) {
            role = projection::gate;
        } else if (std::strcmp(suffix, ".ffn_up.weight") == 0) {
            role = projection::up;
        }
    } else if (k == intermediate && m == hidden && std::strcmp(suffix, ".ffn_down.weight") == 0) {
        role = projection::down;
    } else if (k == hidden && m == attention) {
        if (std::strcmp(suffix, ".attn_q.weight") == 0) {
            role = projection::q;
        } else if (std::strcmp(suffix, ".attn_gate.weight") == 0) {
            role = projection::attn_gate;
        }
    } else if (k == attention && m == hidden && std::strcmp(suffix, ".attn_output.weight") == 0) {
        role = projection::attn_output;
    }
    return {role, layer};
}

inline bool is_ffn(projection role) {
    return role == projection::gate || role == projection::up || role == projection::down;
}

inline bool is_attn(projection role) {
    return role == projection::q || role == projection::attn_gate || role == projection::attn_output;
}

inline bool matrix(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && t->data &&
        t->ne[1] >= 1 && t->ne[1] <= 512 && t->ne[2] == 1 && t->ne[3] == 1 &&
        ggml_is_contiguous(t) && reinterpret_cast<uintptr_t>(t->data) % alignof(float) == 0;
}

inline bool canonical(const ggml_tensor * w) {
    return w && !w->extra && w->data && w->buffer &&
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

inline bool matmul(const ggml_tensor * t) {
    if (!matrix(t) || t->op != GGML_OP_MUL_MAT || t->view_src ||
        (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        ggml_get_op_params_i32(t, 1) != GGML_HINT_NONE ||
        ggml_prec_get_src(t, 1) != GGML_PREC_UNDEFINED ||
        ggml_prec_get_acc(t) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const auto * w = t->src[0];
    const auto * x = t->src[1];
    for (int source = 2; source < GGML_MAX_SRC; ++source) {
        if (t->src[source]) {
            return false;
        }
    }
    return canonical(w) && matrix(x) && x->ne[0] == w->ne[0] &&
        t->ne[0] == w->ne[1] && t->ne[1] == x->ne[1];
}

inline bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t second = reinterpret_cast<uintptr_t>(b->data);
    return first <= second ? second - first < ggml_nbytes(a) : first - second < ggml_nbytes(b);
}

} // namespace match_detail

inline bool ffn_weight(const ggml_tensor * w, bool target_arch = false) {
    return match_detail::is_ffn(match_detail::identify(w, target_arch).role);
}

inline bool attn_weight(const ggml_tensor * w, bool target_arch = false) {
    return match_detail::is_attn(match_detail::identify(w, target_arch).role);
}

inline bool find(const ggml_cgraph * graph, int i, bool ffn, bool attn, match & result, bool target_arch = false) {
    using namespace match_detail;
    result = {};
    if (!graph || i < 0 || i >= graph->n_nodes) {
        return false;
    }
    auto * first = graph->nodes[i];
    if (!first || first->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const auto first_id = identify(first->src[0], target_arch);
    if (attn && is_attn(first_id.role) && matmul(first) &&
        !overlaps(first, first->src[0]) && !overlaps(first, first->src[1])) {
        result = {first->src[1], nullptr, nullptr, first->src[0], first, 0};
        return true;
    }
    if (!ffn || i > graph->n_nodes - 4 ||
        (first_id.role != projection::up && first_id.role != projection::gate)) {
        return false;
    }

    auto * second = graph->nodes[i+1];
    auto * glu = graph->nodes[i+2];
    auto * out = graph->nodes[i+3];
    if (!second || !glu || !out ||
        second->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || out->op != GGML_OP_MUL_MAT) {
        return false;
    }
    auto * gate = first_id.role == projection::gate ? first : second;
    auto * up = first_id.role == projection::up ? first : second;
    const auto second_id = identify(second->src[0], target_arch);
    const auto down_id = identify(out->src[0], target_arch);
    const auto expected = first_id.role == projection::gate ? projection::up : projection::gate;
    if (second_id.role != expected || down_id.role != projection::down ||
        first_id.layer != second_id.layer || first_id.layer != down_id.layer ||
        first->src[1] != second->src[1] || glu->src[0] != gate || glu->src[1] != up || out->src[1] != glu ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
        !matrix(glu) || glu->view_src || !ggml_are_same_shape(glu, first) ||
        !matmul(first) || !matmul(second) || !matmul(out)) {
        return false;
    }
    for (int source = 2; source < GGML_MAX_SRC; ++source) {
        if (glu->src[source]) {
            return false;
        }
    }
    if (!ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT}, {i+3})) {
        return false;
    }
    auto * input = first->src[1];
    // ggml can recycle a dead normalized activation for the final FFN
    // output. Only accept an exact, non-view reuse with both uses inside the
    // split. Each tile snapshots its input on both lanes before writing it.
    if (overlaps(out, input) && (out->data != input->data ||
            i < 1 || graph->nodes[i-1] != input || input->op == GGML_OP_NONE ||
            input->view_src || (input->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT |
                                               GGML_TENSOR_FLAG_PARAM | GGML_TENSOR_FLAG_LOSS)) ||
            !ggml_are_same_shape(input, out) || !ggml_node_has_n_uses(graph, i-1, 2))) {
        return false;
    }
    for (const auto * read : {gate->src[0], up->src[0], out->src[0]}) {
        if (overlaps(out, read)) {
            return false;
        }
    }
    result = {input, gate->src[0], up->src[0], out->src[0], out, 3};
    return true;
}

} // namespace muse38l
