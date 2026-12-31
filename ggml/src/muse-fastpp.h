#pragma once
#include <cstdlib>
#include <cstring>

// Shared by llama and CUDA. Never override a GSQ dispatch or packed layout.
inline bool muse_fastpp_enabled() {
    static const bool active = [] {
        const auto is = [](const char * name, const char * expected) {
            const char * value = std::getenv(name);
            return value && std::strcmp(value, expected) == 0;
        };
        return is("MUSE_38C_FASTPP", "1") && is("MUSE_LC_38C", "1") &&
               is("MUSE_KV_DIRECT", "10") && is("MUSE_IQ2_1M", "1") &&
               is("MUSE_HOST_KV", "1") && is("MUSE_GPU_PREFIX", "32768") &&
               is("MUSE_1M_TILE", "64") && !std::getenv("MUSE_38F_GSQ") &&
               !std::getenv("MUSE_LC_38D_PREFILL");
    }();
    return active;
}

// GSQ owns the projection layout. Only share the extended attention limit.
inline bool muse_gsq_fastpp() {
    static const bool active = [] {
        const auto eq = [](const char * key, const char * value) {
            const char * s = std::getenv(key);
            return s && std::strcmp(s, value) == 0;
        };
        return eq("MUSE_38F_FASTPP", "1") && eq("MUSE_38F_GSQ", "1") &&
               eq("MUSE_38G", "1") && eq("MUSE_38G_PREFILL", "1") &&
               eq("MUSE_LC_38D_PREFILL", "1") && eq("MUSE_LC_38D_PREFIX", "65536") &&
               eq("MUSE_GPU_PREFIX", "65536") && eq("MUSE_LC_38C", "1") &&
               eq("MUSE_KV_DIRECT", "10") && eq("MUSE_HOST_KV", "1") &&
               eq("MUSE_IQ2_1M", "1") && eq("MUSE_1M_TILE", "64") &&
               !std::getenv("MUSE_38C_FASTPP") && !std::getenv("MUSE_38E_TREE");
    }();
    return active;
}

inline int muse_prefill_limit() {
    return muse_fastpp_enabled() || muse_gsq_fastpp() ? 256 : 64;
}
