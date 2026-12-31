#pragma once

#include "ggml-backend.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace muse38k_io {

inline void check_size(size_t size, size_t pos, size_t len) {
    if (pos > size || len > size-pos) throw std::runtime_error("truncated mapped KV run");
}

// Avoid a second tensor-sized allocation during SSD save/restore. The
// fallback still handles the draft, SWA, GPU-only and non-contiguous runs.
inline void * mapped(ggml_tensor * tensor, size_t offset, size_t size, bool restore) {
    static const bool enabled = [] {
        for (const auto * key : {"MUSE_38I", "MUSE_38K", "MUSE_38K_STREAM"}) {
            const char * value = std::getenv(key);
            if (!value || std::strcmp(value, "1")) return false;
        }
        return true;
    }();
    if (!enabled || !tensor || !tensor->buffer || !size || tensor->type != GGML_TYPE_Q4_0) return nullptr;
    auto * buft = ggml_backend_buffer_get_type(tensor->buffer);
    auto * dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using lookup = void * (*)(ggml_tensor *, size_t, size_t, bool);
    const auto get = reg ? reinterpret_cast<lookup>(
            ggml_backend_reg_get_proc_address(reg, "muse_38k_mapped_io_v1")) : nullptr;
    return get ? get(tensor, offset, size, restore) : nullptr;
}
} // namespace muse38k_io
