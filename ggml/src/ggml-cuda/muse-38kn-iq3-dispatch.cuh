#pragma once

#include "../muse-38kn.h"
#include "common.cuh"

namespace muse38kn::iq3 {

inline bool enabled_for(ggml_backend_cuda_context & ctx, const uint32_t * weights) {
    if (!enabled(32) || !weights || (uintptr_t(weights) & 15u)) return false;
    const auto & device = ggml_cuda_info().devices[ctx.device];
    return device.warp_size == 32 && device.cc == GGML_CUDA_CC_AMPERE_GA10X &&
            ggml_cuda_highest_compiled_arch(device.cc) == GGML_CUDA_CC_AMPERE_GA10X;
}

inline void report() {
    static const bool once = [] {
        GGML_LOG_INFO("Muse 38k-next compressed IQ3_XXS Tensor Core path active\n");
        return true;
    }();
    (void) once;
}

} // namespace muse38kn::iq3
