#pragma once
#include "commit.cuh"
#include <cstring>

namespace muse_verify {

inline bool prepare_commit(ggml_backend_cuda_context & ctx, const tree & plan, const commit_input * input,
                           commit_policy & policy, commit_layout & layout) {
    if (!input || input->width != plan.size || !input->vocab || !input->is_terminal ||
            input->n_suppressed < 0 || input->n_suppressed > max_suppressed ||
            (input->n_suppressed && !input->suppressed) ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X) return false;
    for (int row = 1; row < plan.size; ++row) {
        if (input->is_terminal(input->vocab, plan.token[row])) return false;
    }
    policy.n_suppressed = input->n_suppressed;
    if (policy.n_suppressed) {
        std::memcpy(policy.suppressed, input->suppressed, sizeof(policy.suppressed[0])*policy.n_suppressed);
    }
    const auto native_type = ggml_backend_cuda_buffer_type(ctx.device);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const auto mapped_type = muse_cuda_host_kv_type(native_type);
#else
    const ggml_backend_buffer_type_t mapped_type = nullptr;
#endif
    for (int cache = 0; cache < 2; ++cache) {
        const auto & source = input->cache[cache];
        if (source.count == 0 || source.count > max_cache_tensors - layout.n_tensors) return false;
        for (size_t j = 0; j < source.count; ++j) {
            const auto * tensor = source.tensors[j];
            if (!tensor || !tensor->buffer || tensor->view_src || !ggml_backend_buffer_is_cuda(tensor->buffer) ||
                    !tensor->data || uintptr_t(tensor->data) % alignof(uint4) ||
                    tensor->nb[1] == 0 || tensor->nb[1] % sizeof(uint4) ||
                    tensor->nb[1] / sizeof(uint4) > UINT32_MAX) return false;
            const auto & buffer = *static_cast<ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
            if (buffer.device != ctx.device) return false;
            if (buffer.mapped_host) {
                // This allocator pins the canonical KV rows and requires the
                // CUDA address to be the same UVA alias as the CPU address.
                if (!source.mapped_invalidation || tensor->buffer->buft != mapped_type || buffer.dev_ptr != buffer.mapped_host ||
                        buffer.mapped_size != tensor->buffer->size ||
                        !mapped_rows_fit(buffer.mapped_host, buffer.mapped_size, tensor->data,
                            tensor->nb[1], tensor->ne[1])) return false;
            } else if (tensor->buffer->buft != native_type) {
                return false;
            }
            for (int row = 0; row < plan.size; ++row) {
                const int64_t slot = source.slots[row];
                if (slot < 0 || slot >= tensor->ne[1] || slot > UINT32_MAX) return false;
                layout.slots[cache][row] = uint32_t(slot);
            }
            auto & rows = layout.tensors[layout.n_tensors++];
            rows = {static_cast<uint4 *>(tensor->data), uint32_t(tensor->nb[1] / sizeof(uint4)), uint8_t(cache)};
        }
    }
    return true;
}

} // namespace muse_verify
