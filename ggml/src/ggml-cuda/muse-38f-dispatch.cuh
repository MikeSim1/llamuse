#pragma once
#include "common.cuh"
#include "muse-38f-plan.h"
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_set>

namespace muse_38f {

// A disabled kind retains its 38d layout and dispatch. Never reinterpret an
// already packed tensor as ordinary GGUF data when switching a kernel off.
inline bool allowed(ggml_type type) {
    static const uint64_t disabled = [] {
        const char * list = std::getenv("MUSE_38F_EXCLUDE");
        if (!list || !*list) return uint64_t(0);
        const std::string names = std::string(",") + list + ",";
        uint64_t mask = 0;
        for (auto candidate : {GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS,
                GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
                GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
            std::string key = ggml_type_name(candidate);
            for (auto & ch : key) if (ch >= 'a' && ch <= 'z') ch -= 'a' - 'A';
            if (names.find("," + key + ",") != std::string::npos) {
                mask |= uint64_t(1) << unsigned(candidate);
            }
        }
        return mask;
    }();
    return unsigned(type) < 64 && !(disabled & (uint64_t(1) << unsigned(type)));
}

inline bool target(const ggml_tensor * w) {
    if (!w || !ggml_is_matrix(w)) return false;
    const int64_t k = w->ne[0], m = w->ne[1];
    if (k == 6656 && m == 202048) {
        return w->type == GGML_TYPE_IQ4_XS && !std::strcmp(w->name, "output.weight");
    }
    if (std::strncmp(w->name, "blk.", 4)) return false;
    const char * p = w->name + 4;
    if (*p < '0' || *p > '9') return false;
    int layer = *p++ - '0';
    if (*p >= '0' && *p <= '9') layer = 10*layer + *p++ - '0';
    if (layer >= 52 || *p != '.') return false;
    if (k == 6656 && m == 4096) {
        return !std::strcmp(p, ".attn_q.weight") || !std::strcmp(p, ".attn_gate.weight");
    }
    if (k == 6656 && m == 19968) {
        return !std::strcmp(p, ".ffn_gate.weight") || !std::strcmp(p, ".ffn_up.weight");
    }
    return m == 6656 && ((k == 4096 && !std::strcmp(p, ".attn_output.weight")) ||
                         (k == 19968 && !std::strcmp(p, ".ffn_down.weight")));
}

inline bool canonical(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                      const ggml_tensor * x, const ggml_tensor * y) {
    if (!enabled() || ctx.device != 0 || !w || !x || !y ||
        !projection_width(int(x->ne[1])) || !allowed(w->type)) return false;
    const auto & dev = ggml_cuda_info().devices[0];
    if (dev.cc != GGML_CUDA_CC_AMPERE_GA10X || dev.warp_size != 32 ||
        ggml_cuda_highest_compiled_arch(dev.cc) != GGML_CUDA_CC_AMPERE_GA10X) return false;
    return w->op == GGML_OP_NONE && !w->view_src && !(w->flags & GGML_TENSOR_FLAG_PARAM) &&
           w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           w->data && x->data && y->data && ggml_is_matrix(x) && ggml_is_matrix(y) &&
           x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && y->op == GGML_OP_MUL_MAT &&
           y->src[0] == w && y->src[1] == x && !y->src[2] &&
           x->ne[0] == w->ne[0] && y->ne[0] == w->ne[1] && y->ne[1] == x->ne[1] &&
           ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y) &&
           !(uintptr_t(w->data) & 3u) && !(uintptr_t(x->data) & 15u) && !(uintptr_t(y->data) & 3u) &&
           target(w);
}

// One line per unique dispatch, including graph capture. This is not a
// token counter: a captured graph can replay without re-entering the host.
inline bool audit_enabled() {
    static const bool active = [] {
        const char * value = std::getenv("MUSE_38F_AUDIT");
        return value && !std::strcmp(value, "1") && enabled();
    }();
    return active;
}

// DFlash reuses several target names in its five blocks. Its K/V width
// and input projection distinguish it without reading device memory.
inline bool & audit_draft() {
    static thread_local bool draft = false;
    return draft;
}

inline void audit(const ggml_tensor * w, int n, const char * route) {
    if (!audit_enabled() || audit_draft() || !projection_width(n) || !target(w)) return;
    static std::mutex lock;
    static std::unordered_set<std::string> seen;
    std::string key = std::string(w->name) + " " + ggml_type_name(w->type) + " " +
        std::to_string(w->ne[0]) + " " + std::to_string(w->ne[1]) + " " + std::to_string(n) + " " + route;
    {
        std::lock_guard<std::mutex> guard(lock);
        if (!seen.insert(key).second) return;
    }
    GGML_LOG_INFO("Muse 38f dispatch %s\n", key.c_str());
}

} // namespace muse_38f
