#pragma once

#include "muse-38kn-cross-layer.cuh"

namespace muse38kn::cross_layer {

static int layer_index(const char * name, const char * suffix) {
    if (std::strncmp(name, "blk.", 4) != 0) return -1;
    const char * p = name + 4;
    if (*p < '0' || *p > '9') return -1;
    int layer = *p++ - '0';
    if (*p >= '0' && *p <= '9') layer = layer * 10 + *p++ - '0';
    return layer < 52 && std::strcmp(p, suffix) == 0 ? layer : -1;
}

template<int Kind>
static void launch(cudaStream_t stream, int tokens, const ggml_tensor * x, const ggml_tensor * w,
                   const ggml_tensor * residual, const ggml_tensor * w2,
                   ggml_tensor * sum, ggml_tensor * next, float eps, float eps2, uint32_t * activation) {
    const auto * in = static_cast<const float4 *>(x->data);
    const auto * post_weight = static_cast<const float4 *>(w->data);
    const auto * residual_input = static_cast<const float4 *>(residual->data);
    const auto * pre_weight = static_cast<const float4 *>(w2->data);
    auto * residual_output = static_cast<float4 *>(sum->data);
    auto * normalized = static_cast<float4 *>(next->data);
    if (tokens <= 8) {
        norm_pair<Kind, false><<<tokens, 1024, 0, stream>>>(in, post_weight, residual_input,
            pre_weight, residual_output, normalized, eps, eps2, width, activation);
    } else {
        norm_pair<Kind, true><<<tokens, 1024, 0, stream>>>(in, post_weight, residual_input,
            pre_weight, residual_output, normalized, eps, eps2, width, activation);
    }
}

bool project(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
             const ggml_tensor * residual, const ggml_tensor * w2,
             ggml_tensor * sum, ggml_tensor * next, ggml_tensor * query, float eps, float eps2, int kind) {
    const auto * weights = query->src[0];
    const int tokens = int(next->ne[1]);
    if (tokens < 2 || tokens > 16 || next->ne[0] != width || query->ne[0] != 4096 ||
        !muse_38f::canonical(ctx, weights, next, query) || ggml_get_op_params_i32(query, 1) != GGML_HINT_NONE) {
        return false;
    }

    const int previous_layer = layer_index(w->name, ".post_ffw_norm.weight");
    const int query_layer = layer_index(weights->name, ".attn_q.weight");
    if (previous_layer < 0 || query_layer != previous_layer + 1 ||
        layer_index(w2->name, ".attn_norm.weight") != query_layer) {
        return false;
    }

    if ((kind == 4 && (weights->type != GGML_TYPE_Q4_K || std::getenv("MUSE_KW"))) ||
        (kind == 3 && weights->type != GGML_TYPE_IQ3_S) ||
        (kind == 5 && weights->type != GGML_TYPE_IQ2_S) ||
        (kind == 7 && weights->type != GGML_TYPE_IQ3_XXS) ||
        (kind != 3 && kind != 4 && kind != 5 && kind != 7)) {
        return false;
    }

    // Leave older alternate IQ2 projection dispatches under their own controls.
    if (kind == 5 && (std::getenv("MUSE_NEXT_TENSOR") || std::getenv("MUSE_NEXT_CUDA"))) {
        return false;
    }
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    for (const auto * tensor : {x, w, residual, w2, static_cast<const ggml_tensor *>(sum),
                               static_cast<const ggml_tensor *>(next), weights, static_cast<const ggml_tensor *>(query)}) {
        if (!tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != buft ||
            (uintptr_t(tensor->data) & 15u)) {
            return false;
        }
    }
    // Both adjacent layer outputs remain visible to their other graph users.
    const ggml_tensor * outputs[] = {sum, next, weights};
    const uintptr_t out = uintptr_t(query->data);
    const size_t size = ggml_nbytes(query);
    for (const auto * tensor : outputs) {
        const uintptr_t other = uintptr_t(tensor->data);
        if ((out <= other && other - out < size) ||
            (other < out && out - other < ggml_nbytes(tensor))) {
            return false;
        }
    }

    const auto stream = ctx.stream();
    // The ordinary query projection reserves the same number of words.
    ggml_cuda_pool_alloc<uint32_t> packed(ctx.pool(), packed_words(tokens));
    const auto * weight_words = static_cast<const uint32_t *>(weights->data);
    auto * out_values = static_cast<float *>(query->data);
    const int channels = int(query->ne[0]);
    const bool alt = kind == 7 && iq3::enabled_for(ctx, weight_words);

    switch (kind) {
        case 3: launch<3>(stream, tokens, x, w, residual, w2, sum, next, eps, eps2, packed.get()); break;
        case 4: launch<4>(stream, tokens, x, w, residual, w2, sum, next, eps, eps2, packed.get()); break;
        case 5: launch<5>(stream, tokens, x, w, residual, w2, sum, next, eps, eps2, packed.get()); break;
        case 7: launch<7>(stream, tokens, x, w, residual, w2, sum, next, eps, eps2, packed.get()); break;
        default: GGML_ABORT("Invalid packed attention query layout");
    }
    CUDA_CHECK(cudaGetLastError());

    if (kind == 4) {
        muse_38f::project_q4(weight_words, packed.get(), out_values, width, channels, tokens, channels, stream);
    } else if (alt) {
        if (tokens <= 8) {
            iq3::launch<1>(weight_words, packed.get(), out_values, width, channels, tokens, channels, stream);
        } else {
            iq3::launch<2>(weight_words, packed.get(), out_values, width, channels, tokens, channels, stream);
        }
        iq3::report();
    } else {
        muse_38f::project(kind, weight_words, packed.get(), out_values, width, channels, tokens, channels, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    muse_38f::audit(weights, tokens, "cross-layer-query");
    static const bool reported = [] {
        GGML_LOG_INFO("Muse 38k-next cross-layer residual and query packing active\n");
        return true;
    }();
    (void) reported;
    return true;
}

} // namespace muse38kn::cross_layer
