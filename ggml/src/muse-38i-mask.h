#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace muse38i {

// GGML_OP_FLASH_ATTN_EXT src[9] stores one I32 inclusive physical row
// limit per query. This layout requires a contiguous causal prefix.
constexpr int compact_mask_flag = 8;
constexpr int max_context = 1 << 20;
constexpr int fallback_queries = 8;

inline bool mask_option(const char * key) {
    const auto * value = std::getenv(key);
    return value && std::strcmp(value, "1") == 0;
}

inline bool compact_mask_enabled() {
    static const bool enabled = mask_option("MUSE_38I") && mask_option("MUSE_38I_PREFILL");
    return enabled;
}

inline bool validate_mask() {
    static const bool enabled = mask_option("MUSE_38I") && mask_option("MUSE_38I_VALIDATE");
    return enabled;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint16_t causal_mask_bits(int physical_row, int limit) {
    return physical_row <= limit ? uint16_t(0) : uint16_t(0xfc00u);
}

} // namespace muse38i
