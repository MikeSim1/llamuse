#pragma once

#include "ggml.h"

#include <cstdlib>
#include <cstring>

namespace muse38l {

// A target-only flag carried on the original, immutable tensor descriptor. Draft
// layers 0..4 have the same names, dimensions and sometimes even the same types.
constexpr int target_flag = 1 << 23;
static_assert((target_flag & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT |
    GGML_TENSOR_FLAG_PARAM | GGML_TENSOR_FLAG_LOSS | GGML_TENSOR_FLAG_COMPUTE)) == 0, "reserved flag");

inline bool requested(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline bool tagged(const ggml_tensor * t) {
    return t && (t->flags & target_flag) != 0;
}

inline void mark(ggml_tensor * t) {
    if (t) {
        t->flags |= target_flag;
    }
}

} // namespace muse38l
