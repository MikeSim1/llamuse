#pragma once

#include "muse-38g.h"
#include "muse-38g-compensate-kernels.cuh"
#include "muse-38g-mixed-attn.cuh"

namespace muse_compensate {

static bool apply(ggml_backend_cuda_context & ctx, const ggml_tensor * original, ggml_tensor * compact,
        const int * selected, int rows, int n, int nq, int cpu, void * mixed_scratch = nullptr) {
    static const bool enabled = muse38g::enabled("MUSE_38G_COMPENSATE");
    static const float fraction = muse38g::integer("MUSE_38G_COMPENSATE_PERCENT", 100, 1, 100)/100.0f;
    if (!enabled || muse_lc_reference || !dense_attention::current.decode() || cpu ||
            !selected || nq < 1 || nq > 32 || rows <= 0 || rows%page_rows ||
            n <= rows || n > max_context || n%page_rows || original->src[5]) {
        return false;
    }

    const auto * k = original->src[1];
    const auto * v = original->src[2];
    const auto * mask = original->src[3];
    const auto * selected_k = compact->src[1];
    const auto * selected_v = compact->src[2];
    const auto * selected_mask = compact->src[3];
    const int groups = int(selected_k->ne[3]);
    const int heads = int(selected_k->ne[2]);
    const int mask_queries = int(selected_mask->ne[1]);
    const size_t pitch = heads*4*sizeof(block_q4_0);
    float alibi = 0.0f;
    std::memcpy(&alibi, compact->op_params + 1, sizeof(float));
    if (alibi != 0.0f || !mask || mask->type != GGML_TYPE_F16 || mask->ne[0] < n ||
            mask->ne[1] < nq || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            mask->nb[0] != sizeof(half) || mask->nb[1]%sizeof(half) ||
            k->type != GGML_TYPE_Q4_0 || v->type != GGML_TYPE_Q4_0 ||
            k->ne[0] != dim || v->ne[0] != dim || k->ne[2] != 2 || v->ne[2] != 2 ||
            k->ne[1] != n || v->ne[1] != n || k->ne[3] != 1 || v->ne[3] != 1 ||
            k->nb[2] != 4*sizeof(block_q4_0) || v->nb[2] != k->nb[2] ||
            k->nb[1] != k->nb[2]*2 || v->nb[1] != k->nb[1] ||
            (groups != 1 && groups != 2) || heads*groups != 2 ||
            selected_k->ne[1] != rows || selected_v->ne[1] != rows ||
            selected_k->nb[1] != pitch || selected_v->nb[1] != pitch ||
            selected_k->nb[3] != rows*pitch || selected_v->nb[3] != rows*pitch ||
            selected_mask->type != GGML_TYPE_F16 ||
            selected_mask->ne[0] != rows || selected_mask->ne[2] != 1 || selected_mask->ne[3] != groups ||
            mask_queries < nq || mask_queries > 32 ||
            selected_mask->nb[3] != size_t(mask_queries)*selected_mask->nb[1]) {
        return false;
    }

    const int extended = rows + strata;
    const size_t plane = size_t(groups)*extended*pitch;
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<stratum> plan(ctx.pool(), groups*strata);
    ggml_cuda_pool_alloc<char> storage(ctx.pool(), 2*plane + size_t(groups)*mask_queries*extended*sizeof(half));
    char * packed_k = storage.get();
    char * packed_v = packed_k + plane;
    auto * packed_mask = reinterpret_cast<half *>(packed_v + plane);

    plan_strata<<<dim3(strata, groups), threads, 0, stream>>>(static_cast<const half *>(mask->data),
        int(mask->nb[1]/sizeof(half)), nq, n/page_rows, selected, rows/page_rows, plan.get());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy2DAsync(packed_k, size_t(extended)*pitch, selected_k->data, size_t(rows)*pitch,
        size_t(rows)*pitch, groups, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpy2DAsync(packed_v, size_t(extended)*pitch, selected_v->data, size_t(rows)*pitch,
        size_t(rows)*pitch, groups, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpy2DAsync(packed_mask, extended*sizeof(half), selected_mask->data,
        selected_mask->nb[1], rows*sizeof(half), mask_queries*groups, cudaMemcpyDeviceToDevice, stream));
    summarize_q4<<<dim3(strata, 2, groups), threads, 0, stream>>>(
        static_cast<const block_q4_0 *>(k->data), static_cast<const block_q4_0 *>(v->data), int(k->nb[1]/sizeof(block_q4_0)),
        reinterpret_cast<block_q4_0 *>(packed_k + size_t(rows)*pitch),
        reinterpret_cast<block_q4_0 *>(packed_v + size_t(rows)*pitch), int(pitch/sizeof(block_q4_0)),
        heads, extended, plan.get(), packed_mask + rows, extended, nq, mask_queries, fraction);
    CUDA_CHECK(cudaGetLastError());

    auto op = *compact, keys = *compact->src[1], values = *compact->src[2], masks = *compact->src[3];
    keys.data = packed_k;
    values.data = packed_v;
    keys.ne[1] = values.ne[1] = extended;
    keys.nb[3] = values.nb[3] = size_t(extended)*pitch;
    if (groups > 1) keys.nb[2] = values.nb[2] = keys.nb[3];
    masks.data = packed_mask;
    masks.ne[0] = extended;
    masks.nb[1] = size_t(extended)*sizeof(half);
    masks.nb[2] = masks.nb[3] = masks.nb[1]*mask_queries;
    op.src[1] = &keys;
    op.src[2] = &values;
    op.src[3] = &masks;
    // log(count) gives one pseudo row the mass of count equal logits.
    // This is exact for equal rows without requantization error.
    if (!muse_38g_mixed_attention(ctx, &op, k, v, selected, rows, mixed_scratch)) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128, 128, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, &op);
    }

    static const bool logged = [] {
        GGML_LOG_INFO("Muse 38g omitted attention compensation active (256 strata)\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}

} // namespace muse_compensate
