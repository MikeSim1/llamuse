#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-cuda.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cstring>

namespace dense_portable {

constexpr int page_rows = 256;
constexpr int max_pages = 4096;
constexpr int threads = 256;

static bool kv_layout(const ggml_tensor * t) {
    if (!t || !t->view_src || t->view_offs != 0 || t->data != t->view_src->data ||
            t->ne[2] < 1 || t->ne[3] != 1 ||
            (t->type != GGML_TYPE_Q4_0 && t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_F16)) return false;

    const size_t head_bytes = ggml_row_size(t->type, t->ne[0]);
    return t->nb[0] == ggml_type_size(t->type) && t->nb[2] == head_bytes &&
           t->nb[1] == size_t(t->ne[2])*head_bytes && t->view_src->nb[1] == t->nb[1];
}

static bool eligible(const ggml_tensor * dst) {
    if (dst->op != GGML_OP_FLASH_ATTN_EXT || !dst->data || !ggml_is_contiguous(dst)) return false;

    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    if (!q || !k || !v || !mask || q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (q->ne[0] != 64 && q->ne[0] != 128 && q->ne[0] != 256) ||
            q->ne[1] < 1 || q->ne[1] > 8 || q->ne[3] != 1 ||
            k->ne[0] != q->ne[0] || v->ne[0] != q->ne[0] || k->ne[2] < 1 || q->ne[2] < 1 ||
            q->ne[2]%k->ne[2] != 0 || q->ne[2]/k->ne[2] > 32 ||
            k->ne[2] != v->ne[2] || k->ne[1] != v->ne[1] ||
            k->ne[1] <= 0 || k->ne[1] > max_pages*page_rows || k->ne[1]%page_rows ||
            mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] ||
            mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            mask->nb[0] != sizeof(half) || mask->nb[1]%alignof(half) ||
            !kv_layout(k) || !kv_layout(v) || k->view_src == v->view_src) return false;

    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) return false;
    }
    // Indexed rows and window-specific masks use their own sparse policy.
    if (ggml_get_op_params_i32(dst, 4) != 0) return false;

    float max_bias = 0;
    std::memcpy(&max_bias, dst->op_params + 1, sizeof(max_bias));
    if (max_bias != 0.0f) return false;

    const auto buft = ggml_backend_cuda_buffer_type(ggml_cuda_get_device());
    for (const auto * t : {q, k, v, mask, dst}) {
        if (!t->data || !t->buffer || ggml_backend_buffer_get_type(t->buffer) != buft) return false;
    }
    return true;
}

template<int items>
static __global__ void select_pages(const float * mass, int mass_pages, int pages, int keep,
        int sinks, int recent, int * indices) {
    using sort_t = cub::BlockRadixSort<uint64_t, threads, items>;
    using scan_t = cub::BlockScan<int, threads>;
    __shared__ union {
        typename sort_t::TempStorage sort;
        typename scan_t::TempStorage scan;
    } storage;
    __shared__ unsigned selected[threads*items/32];

    uint64_t keys[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int p = threadIdx.x*items + i;
        const float attention = p < mass_pages ? mass[p] : 0.0f;
        const uint32_t priority = p < sinks || (p >= pages - recent && p < pages) ? 0xffffffffu :
            isfinite(attention) && attention > 0.0f ? __float_as_uint(attention) + 1 : 1u;
        keys[i] = p < pages ? (uint64_t(priority) << 32) | uint32_t(p) : 0;
    }
    sort_t(storage.sort).SortDescending(keys);
    if (threadIdx.x < threads*items/32) selected[threadIdx.x] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < items; ++i) {
        if (threadIdx.x*items + i < keep) {
            const uint32_t p = uint32_t(keys[i]);
            atomicOr(&selected[p/32], 1u << (p%32));
        }
    }
    __syncthreads();

    // Physical order keeps the original positional mask and causal padding.
    int flags[items], offsets[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int p = threadIdx.x*items + i;
        flags[i] = (selected[p/32] >> (p%32)) & 1u;
    }
    scan_t(storage.scan).ExclusiveSum(flags, offsets);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        if (flags[i]) indices[offsets[i]] = threadIdx.x*items + i;
    }
}

template<typename word>
static __global__ void copy_pages(const word * src, word * dst, const int * indices, size_t words_per_page) {
    const int page = blockIdx.y;
    const size_t offset = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (offset < words_per_page) {
        dst[page*words_per_page + offset] = src[indices[page]*words_per_page + offset];
    }
}

static void gather(const ggml_tensor & src, ggml_tensor & dst, const int * indices, int pages, cudaStream_t stream) {
    const size_t bytes = page_rows*src.nb[1];
    if (src.nb[1]%sizeof(uint4) == 0 &&
            ((uintptr_t(src.data) | uintptr_t(dst.data))%alignof(uint4) == 0)) {
        const size_t words = bytes/sizeof(uint4);
        copy_pages<<<dim3((words + threads - 1)/threads, pages), threads, 0, stream>>>(
                static_cast<const uint4 *>(src.data), static_cast<uint4 *>(dst.data), indices, words);
    } else {
        const size_t words = bytes/sizeof(uint16_t);
        copy_pages<<<dim3((words + threads - 1)/threads, pages), threads, 0, stream>>>(
                static_cast<const uint16_t *>(src.data), static_cast<uint16_t *>(dst.data), indices, words);
    }
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void copy_mask(const half * src, half * dst, const int * indices, size_t stride) {
    const size_t query = blockIdx.y;
    const size_t source = size_t(indices[blockIdx.x])*page_rows + threadIdx.x;
    const size_t target = size_t(query*gridDim.x + blockIdx.x)*page_rows + threadIdx.x;
    dst[target] = src[query*stride + source];
}

static bool compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * mass,
        int evidence_pages, int rows, int sinks, int recent) {
    if (!mass || evidence_pages < 1 || rows <= 0 || sinks < 0 || recent <= 0 ||
            rows%page_rows || sinks%page_rows || recent%page_rows ||
            sinks >= rows || recent >= rows - sinks ||
            !eligible(dst) || rows >= dst->src[1]->ne[1]) return false;

    const auto stream = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;

    auto op = *dst, key = *dst->src[1], value = *dst->src[2], mask = *dst->src[3];
    for (auto * t : {&key, &value}) {
        t->ne[1] = rows;
        t->nb[3] = rows*t->nb[1];
        t->view_src = nullptr;
        t->view_offs = 0;
    }
    const int nq = int(dst->src[0]->ne[1]);
    mask.ne[0] = rows;
    mask.ne[1] = nq;
    mask.nb[1] = rows*sizeof(half);
    mask.nb[2] = mask.nb[3] = nq*mask.nb[1];
    mask.view_src = nullptr;
    mask.view_offs = 0;
    op.src[1] = &key;
    op.src[2] = &value;
    op.src[3] = &mask;
    const auto kernel = ggml_cuda_get_best_fattn_kernel(ctx.device, &op);
    if (kernel == BEST_FATTN_KERNEL_NONE ||
            ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, &op) >
            ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, dst)) return false;

    const int pages = int(dst->src[1]->ne[1]/page_rows);
    const int keep = rows/page_rows;
    evidence_pages = std::min(evidence_pages, pages);
    ggml_cuda_pool_alloc<int> indices(ctx.pool(), keep);
    sinks /= page_rows;
    recent /= page_rows;
    if (pages <= 1024) {
        select_pages<4><<<1, threads, 0, stream>>>(mass, evidence_pages, pages, keep, sinks, recent, indices.get());
    } else if (pages <= 2048) {
        select_pages<8><<<1, threads, 0, stream>>>(mass, evidence_pages, pages, keep, sinks, recent, indices.get());
    } else {
        select_pages<16><<<1, threads, 0, stream>>>(mass, evidence_pages, pages, keep, sinks, recent, indices.get());
    }
    CUDA_CHECK(cudaGetLastError());

    const size_t k_bytes = rows*key.nb[1];
    const size_t v_bytes = rows*value.nb[1];
    ggml_cuda_pool_alloc<char> packed(ctx.pool(), k_bytes + v_bytes + mask.nb[3]);
    key.data = packed.get();
    value.data = packed.get() + k_bytes;
    mask.data = packed.get() + k_bytes + v_bytes;
    gather(*dst->src[1], key, indices.get(), keep, stream);
    gather(*dst->src[2], value, indices.get(), keep, stream);
    copy_mask<<<dim3(keep, nq), page_rows, 0, stream>>>(
            static_cast<const half *>(dst->src[3]->data), static_cast<half *>(mask.data),
            indices.get(), dst->src[3]->nb[1]/sizeof(half));
    CUDA_CHECK(cudaGetLastError());

    static const bool once = [=] {
        GGML_LOG_INFO("Dense sparse attention active, width=%d kept=%d query_heads=%d kv_heads=%d\n",
            pages*page_rows, rows, int(dst->src[0]->ne[2]), int(key.ne[2]));
        return true;
    }();
    GGML_UNUSED(once);
    switch (kernel) {
        case BEST_FATTN_KERNEL_MMA_F16: ggml_cuda_flash_attn_ext_mma_f16(ctx, &op); break;
        case BEST_FATTN_KERNEL_TILE:    ggml_cuda_flash_attn_ext_tile(ctx, &op); break;
        case BEST_FATTN_KERNEL_VEC:     ggml_cuda_flash_attn_ext_vec(ctx, &op); break;
        default: GGML_ABORT("invalid compact attention kernel");
    }
    return true;
}

} // namespace dense_portable
#endif
