#pragma once

namespace muse_branch_copy {

constexpr int max_tensors = 104;
constexpr int max_moves = 15;
constexpr int max_source_row = 31;

struct packed_rows {
    uint4 * data;
    uint32_t stride;
};

struct copy_plan {
    packed_rows tensors[max_tensors];
    uint32_t source[max_moves];
    uint32_t destination[max_moves];
    int moves;
};

static_assert(sizeof(copy_plan) <= 4096);

static __global__ void compact(copy_plan plan) {
    const auto & rows = plan.tensors[blockIdx.x];
    const uint32_t lane = threadIdx.x;
    if (lane >= rows.stride) {
        return;
    }
    // A lane owns the same bytes in every row. Preserve the move order:
    // a later destination can also be the source of an earlier move.
    for (int i = 0; i < plan.moves; ++i) {
        rows.data[size_t(plan.destination[i])*rows.stride + lane] =
            rows.data[size_t(plan.source[i])*rows.stride + lane];
    }
}

static bool submit(ggml_backend_t backend, const ggml_tensor * const * tensors, size_t count,
                   const int64_t * slots, const int * path, int width) {
    if (!ggml_backend_is_cuda(backend) || count == 0 || count > max_tensors ||
        width < 2 || width > max_moves + 1) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ctx.device != 0 || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X) {
        return false;
    }
    copy_plan plan{};
    uint32_t max_stride = 0;
    for (size_t t = 0; t < count; ++t) {
        const auto * tensor = tensors[t];
        if (!tensor || !tensor->buffer || tensor->view_src ||
            !ggml_backend_buffer_is_cuda(tensor->buffer) ||
            !tensor->data || uintptr_t(tensor->data) % alignof(uint4) ||
            tensor->nb[1] % sizeof(uint4) || tensor->nb[1] == 0 ||
            tensor->nb[1] / sizeof(uint4) > 256) {
            return false;
        }
        const auto & buffer = *static_cast<ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
        if (ctx.device != buffer.device) {
            return false;
        }
        auto & rows = plan.tensors[t];
        rows.data = static_cast<uint4 *>(tensor->data);
        rows.stride = tensor->nb[1] / sizeof(uint4);
        max_stride = std::max(max_stride, rows.stride);
        for (int i = 1; i < width; ++i) {
            if (path[i] < i || path[i] > max_source_row || slots[i] < 0 || slots[path[i]] < 0 ||
                slots[i] >= tensor->ne[1] || slots[path[i]] >= tensor->ne[1]) {
                return false;
            }
        }
    }
    for (int i = 1; i < width; ++i) {
        if (path[i] != i) {
            plan.source[plan.moves] = slots[path[i]];
            plan.destination[plan.moves] = slots[i];
            ++plan.moves;
        }
    }
    if (plan.moves == 0) {
        return true;
    }
    ggml_cuda_set_device(ctx.device);
    const unsigned int threads = (max_stride + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
    compact<<<count, threads, 0, ctx.stream()>>>(plan);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace muse_branch_copy
