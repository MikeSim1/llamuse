#pragma once

#include "muse-38g.h"
#include "muse-38g-mixed-attn.cuh"
#include "muse-38g-compensate.cuh"

namespace muse_lc_heads {

constexpr int page = 256;
constexpr int groups = 2;
constexpr int queries_per_group = 16;
constexpr int width = 128;

// Each group gets a compact source sequence. Its mask copies only physical
// columns selected from the original mask, including explicit branch masks.
static __global__ void gather(const char * k, const char * v, char * out,
        muse_lc_recent_range hot_k, muse_lc_recent_range hot_v,
        const int * picked, int pages, int pitch, int group, dense_attention::bank stored,
        const muse_lc_pages::page_move * moves, muse_lc_pages::bank_view bank) {
    const int words = pitch/sizeof(uint2);
    const int compact_page = blockIdx.x/words;
    const int item = blockIdx.x%words*page + threadIdx.x;
    const int part = item%words;
    const int row = item/words;
    const int physical = picked[compact_page];
    const size_t plane_rows = size_t(pages)*page;
    auto * dst = reinterpret_cast<uint2 *>(out) + ((blockIdx.y*groups + group)*plane_rows + compact_page*page)*words;
    uint2 value{};
    if (physical >= 0) {
        const int base = physical*page;
        const char * in = blockIdx.y ? muse_lc_recent_row(hot_v, v, base, groups*pitch) :
                                      muse_lc_recent_row(hot_k, k, base, groups*pitch);
        if (stored.kv) {
            const int cached = stored.index[physical];
            if (cached >= 0) in = stored.kv + (size_t(blockIdx.y)*stored.rows + cached*page)*groups*pitch;
        }
        const auto move = moves ? moves[compact_page] : muse_lc_pages::page_move{-1, -1};
        if (move.hit >= 0) {
            in = bank.data + (size_t(blockIdx.y)*bank.slots + move.hit)*page*groups*pitch;
        }
        const auto * words_in = reinterpret_cast<const uint2 *>(in);
        const int item_group = (row*groups + group)*words + part;
        value = words_in[item_group];
        if (move.fill >= 0) {
            auto * fill = reinterpret_cast<uint2 *>(bank.data +
                    (size_t(blockIdx.y)*bank.slots + move.fill)*page*groups*pitch);
            const int item_peer = (row*groups + (1 - group))*words + part;
            fill[item_group] = value;
            fill[item_peer] = words_in[item_peer];
        }
    }
    dst[item] = value;
}

static __global__ void gather_mask(const half * src, half * dst, const int * picked, int queries, int pitch) {
    const int group = blockIdx.z;
    const int query = blockIdx.y;
    const int row = blockIdx.x*page + threadIdx.x;
    const int physical = picked[group*gridDim.x + blockIdx.x];
    const int rows = gridDim.x*page;
    dst[(group*gridDim.y + query)*rows + row] = query < queries && physical >= 0 ?
        src[query*pitch + physical*page + threadIdx.x] : __float2half(-CUDART_INF_F);
}

// Flash outputs [width, group_heads, queries, groups] while the attention
// graph expects [width, all_heads, queries]. Interleave by query row.
static __global__ void scatter(const uint4 * src, uint4 * dst, int queries) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    constexpr int group_words = queries_per_group*width*sizeof(float)/sizeof(uint4);
    if (i < group_words*queries*groups) {
        const int group = i/(group_words*queries);
        const int part = i%group_words;
        const int query = (i/group_words)%queries;
        dst[(query*groups + group)*group_words + part] = src[i];
    }
}

} // namespace muse_lc_heads

static bool muse_lc_heads_compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * operation, int keep, int sinks, int recent, dense_attention::evidence evidence, int cpu,
        void * mixed_scratch = nullptr) {
    using namespace muse_lc_heads;
    static const bool enabled = muse38g::enabled("MUSE_38G_HEADS");
    if (!enabled || muse_lc_reference || cpu || operation != dst || !evidence.mass ||
            !dense_attention::current.sparse()) return false;

    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int queries = int(q->ne[1]);
    const size_t pitch = k->nb[2];
    float alibi;
    std::memcpy(&alibi, dst->op_params + 1, sizeof(float));
    if (ctx.device != 0 || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X ||
            queries < 1 || queries > 32 || q->ne[0] != width || q->ne[2] != groups*queries_per_group || q->ne[3] != 1 ||
            q->type != GGML_TYPE_F32 || q->nb[1]%16 || q->nb[2]%16 ||
            k->ne[0] != width || k->ne[2] != groups || v->ne[2] != groups || v->ne[0] != width ||
            k->ne[1] != v->ne[1] || k->ne[3] != 1 || v->ne[3] != 1 || k->type != v->type ||
            (k->type != GGML_TYPE_Q4_0 && k->type != GGML_TYPE_Q8_0) ||
            pitch != ggml_row_size(k->type, width) || pitch%sizeof(uint2) || k->nb[1] != groups*pitch ||
            k->nb[1] != v->nb[1] || alibi != 0.0f ||
            !mask || mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < queries ||
            mask->ne[2] != 1 || mask->ne[3] != 1 || mask->nb[0] != sizeof(half) || mask->nb[1]%sizeof(half) ||
            dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
            dst->ne[0] != width || dst->ne[1] != groups*queries_per_group ||
            dst->ne[2] != queries || dst->ne[3] != 1 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || (uintptr_t(dst->data) | uintptr_t(q->data))%16) return false;

    const int pages = keep/page;
    const int protected_pages = (keep - recent - sinks)/page*dense_attention::settings().reserve/100;
    static const float mass = muse38g::integer("MUSE_38G_HEAD_MASS", 90, 50, 100)/100.0f;
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<int> picked(ctx.pool(), groups*pages);
    for (int group = 0; group < groups; ++group) {
        if (!muse_lc_select(ctx, dst, page, pages, recent/page, sinks/page, picked.get() + group*pages,
                    evidence.mass, evidence.pages, protected_pages, group, mass)) return false;
    }
    static const bool validate = muse38g::enabled("MUSE_38G_HEADS_VALIDATE");
    if (validate) {
        std::vector<int> selected(groups*pages);
        CUDA_CHECK(cudaMemcpyAsync(selected.data(), picked.get(), selected.size()*sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int group = 0; group < groups; ++group) {
            const auto first = selected.begin() + group*pages;
            const auto end = first + pages;
            const auto valid = std::find(first, end, -1);
            GGML_ASSERT(std::all_of(valid, end, [](int p) { return p == -1; }));
            GGML_ASSERT(std::adjacent_find(first, valid, [](int a, int b) { return a >= b; }) == valid);
            GGML_ASSERT(valid - first >= (sinks + recent)/page);
            for (int p = 0; p < sinks/page; ++p) GGML_ASSERT(first[p] == p);
            for (int p = 1; p <= recent/page; ++p) GGML_ASSERT(valid[-p] == k->ne[1]/page - p);
            GGML_LOG_INFO("Muse 38g group %d selected %d of %d pages\n", group, int(valid - first), pages);
        }
    }

    const int padded_queries = (queries + 7)/8*8;
    ggml_cuda_pool_alloc<char> packed(ctx.pool(), 2*groups*size_t(keep)*pitch);
    ggml_cuda_pool_alloc<half> packed_mask(ctx.pool(), groups*size_t(keep)*padded_queries);
    ggml_cuda_pool_alloc<float> packed_out(ctx.pool(), ggml_nelements(dst));
    const auto hot_k = muse_lc_recent_view(k), hot_v = muse_lc_recent_view(v);
    for (int group = 0; group < groups; ++group) {
        const auto * ids = picked.get() + group*pages;
        const auto stage = [&](const muse_lc_pages::page_move * moves, muse_lc_pages::bank_view bank) {
            gather<<<dim3(pages*(pitch/sizeof(uint2)), 2), page, 0, stream>>>(
                    static_cast<const char *>(k->data), static_cast<const char *>(v->data), packed.get(),
                    hot_k, hot_v, ids, pages, int(pitch), group, evidence.stored, moves, bank);
            CUDA_CHECK(cudaGetLastError());
        };
        if (!muse_lc_pages::with_bank(ctx, k, v, hot_k, hot_v, ids, 0, pages, stage)) stage(nullptr, {});
    }
    muse_lc_pages::record_evidence(ctx, k, picked.get(), 0, groups*pages, sinks, int(k->ne[1])-recent);
    gather_mask<<<dim3(pages, padded_queries, groups), page, 0, stream>>>(
            static_cast<const half *>(mask->data), packed_mask.get(), picked.get(), queries, int(mask->nb[1]/sizeof(half)));
    CUDA_CHECK(cudaGetLastError());

    auto q_view = *q, k_view = *k, v_view = *v, mask_view = *mask, op = *dst;
    q_view.ne[2] = queries_per_group;
    q_view.ne[3] = groups;
    q_view.nb[3] = queries_per_group*q->nb[2];
    k_view.data = packed.get();
    v_view.data = packed.get() + groups*size_t(keep)*pitch;
    for (auto * t : {&k_view, &v_view}) {
        t->ne[1] = keep;
        t->ne[2] = 1;
        t->ne[3] = groups;
        t->nb[1] = pitch;
        t->nb[2] = t->nb[3] = size_t(keep)*pitch;
    }
    mask_view.data = packed_mask.get();
    mask_view.ne[0] = keep;
    mask_view.ne[1] = padded_queries;
    mask_view.ne[3] = groups;
    mask_view.nb[1] = keep*sizeof(half);
    mask_view.nb[2] = mask_view.nb[3] = size_t(padded_queries)*mask_view.nb[1];
    op.data = packed_out.get();
    op.ne[1] = queries_per_group;
    op.ne[3] = groups;
    op.nb[2] = queries_per_group*op.nb[1];
    op.nb[3] = queries*op.nb[2];
    for (auto * t : {&q_view, &k_view, &v_view, &mask_view, &op}) {
        t->view_src = nullptr;
        t->view_offs = 0;
    }
    op.src[0] = &q_view;
    op.src[1] = &k_view;
    op.src[2] = &v_view;
    op.src[3] = &mask_view;
    op.op_params[4] = 0;
    const bool compensated = muse_compensate::apply(ctx, dst, &op, picked.get(), keep, int(k->ne[1]), queries, 0, mixed_scratch);
    if (!compensated && !muse_38g_mixed_attention(ctx, &op, k, v, picked.get(), keep, mixed_scratch)) {
        if (k->type == GGML_TYPE_Q4_0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<width,width,8,GGML_TYPE_Q4_0,GGML_TYPE_Q4_0>(ctx, &op);
        } else {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<width,width,8,GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>(ctx, &op);
        }
    }
    const int words = int(ggml_nbytes(dst)/sizeof(uint4));
    scatter<<<(words + 255)/256, 256, 0, stream>>>(reinterpret_cast<const uint4 *>(packed_out.get()),
            reinterpret_cast<uint4 *>(dst->data), queries);
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("Muse 38g per-KV-head sparse attention enabled\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}
