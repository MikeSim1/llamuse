#include "../muse-fastpp.h"
#include "../muse-38i-mask.h"
#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "muse-select.cuh"
#include "dense-evidence.cuh"
#include "muse-38g-mixed-attn.cuh"
#include "muse-38g-pages.cuh"
#include "muse-38g-heads.cuh"
#include "muse-38g-compensate.cuh"
#include "muse-38j-paged.cuh"
#include <string>

namespace muse_lc {

static constexpr int page = 256;

static bool validation() {
    static const bool on = std::getenv("MUSE_LC_VALIDATE") != nullptr;
    return on;
}

static int setting(const char * name, int fallback) {
    const char * s = std::getenv(name);
    if (!s || !*s) return fallback;
    char * end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return *end == 0 && v >= 0 && v <= 1048576 && v%page == 0 ? int(v) : fallback;
}

static int budget(const ggml_tensor * dst) {
    static const int common = setting("MUSE_LC_SPARSE", 0);
    static const int prefill = setting("MUSE_LC_PREFILL", common);
    const int n = dst->src[0]->ne[1] > 8 ? prefill : common;
    if (!common || n < 8192 || n > 147456 || dst->src[1]->ne[1] <= n ||
            dst->src[0]->ne[1] > muse_prefill_limit() || dst->src[5] || muse_kv_direct_mode() != 10) return 0;
    return n;
}

static size_t extra(const ggml_tensor * dst, size_t * mixed_offset = nullptr) {
    int n = budget(dst);
    // Reserve for the largest decode budget before the runtime phase is known.
    const bool causal = ggml_cuda_muse_38i_has_compact_mask(dst);
    if (!causal && dense_attention::enabled() && dst->src[0]->ne[1] <= muse_prefill_limit()) {
        n = std::max(n, std::min(dense_attention::settings().wide, int(dst->src[1]->ne[1])));
    }
    const size_t pitch = dst->src[1]->nb[1];
    const size_t mask = 2*dst->src[0]->ne[1];
    size_t base = std::max(muse_kv_extra(dst), size_t(n)*(2*pitch + mask));
    if (causal) {
        const size_t fallback = size_t(dst->src[1]->ne[1])*muse38i::fallback_queries*sizeof(half);
        return std::max(base, fallback);
    }
    const size_t mixed = muse_38g_mixed::workspace(dst, n);
    if (mixed) {
        base = (base+255) & ~size_t(255);
        if (mixed_offset) *mixed_offset = base;
    }
    return base + mixed;
}

// Upload only selected historical pages. All pages and ring windows are
// aligned to 256 rows, so no individual block can cross a ring wrap.
template<bool cached, bool cache_pages = false>
static __global__ void gather(const char * k, const char * v, char * out,
        muse_lc_recent_range k_hot, muse_lc_recent_range v_hot, const int * ids,
        int first, int rows, int pitch, dense_attention::bank stored,
        const muse_lc_pages::page_move * moves = nullptr, muse_lc_pages::bank_view historical = {}) {
    const int chunks = pitch/sizeof(uint4);
    const int dst_page = first + int(blockIdx.x)/chunks;
    const int word = (int(blockIdx.x)%chunks)*page + threadIdx.x;
    const int src_row = ids[dst_page]*page;
    const auto * src = blockIdx.y ? muse_lc_recent_row(v_hot, v, src_row, pitch) :
                                     muse_lc_recent_row(k_hot, k, src_row, pitch);
    if constexpr (cached) {
        const int at = stored.index[src_row/page];
        if (at >= 0) src = stored.kv + (size_t(blockIdx.y)*stored.rows + at*page)*pitch;
    }
    [[maybe_unused]] int fill = -1;
    [[maybe_unused]] char * bank = nullptr;
    if constexpr (cache_pages) {
        bank = historical.data + size_t(blockIdx.y)*historical.slots*page*pitch;
        const auto move = moves[dst_page];
        if (move.hit >= 0) src = bank + size_t(move.hit)*page*pitch;
        fill = move.fill;
    }
    auto * dest = out + (size_t(blockIdx.y)*rows + dst_page*page)*pitch;
    const uint4 value = reinterpret_cast<const uint4 *>(src)[word];
    reinterpret_cast<uint4 *>(dest)[word] = value;
    if constexpr (cache_pages) {
        if (fill >= 0) reinterpret_cast<uint4 *>(bank + size_t(fill)*page*pitch)[word] = value;
    }
}

static bool gather_historical(ggml_backend_cuda_context & ctx, const ggml_tensor * k, const ggml_tensor * v,
        char * packed, muse_lc_recent_range hot_k, muse_lc_recent_range hot_v, const int * ids,
        int start, int stop, int rows, int pitch, dense_attention::bank stored,
        bool * validate_hit, bool question_evidence) {
    return muse_lc_pages::with_bank(ctx, k, v, hot_k, hot_v, ids, start, stop,
            [&](const muse_lc_pages::page_move * plan, muse_lc_pages::bank_view cached) {
            const auto stream = ctx.stream();
            const dim3 blocks((stop-start)*(pitch/16), 2);
            if (stored.kv) {
                gather<true, true><<<blocks, page, 0, stream>>>(
                    static_cast<const char *>(k->data), static_cast<const char *>(v->data), packed,
                    hot_k, hot_v, ids, start, rows, pitch, stored, plan, cached);
            } else {
                gather<false, true><<<blocks, page, 0, stream>>>(
                    static_cast<const char *>(k->data), static_cast<const char *>(v->data), packed,
                    hot_k, hot_v, ids, start, rows, pitch, {}, plan, cached);
            }
            CUDA_CHECK(cudaGetLastError());
            }, validate_hit, question_evidence);
}

static __global__ void gather_mask(const half * src, half * dst, const int * ids, int stride) {
    const int logical = blockIdx.x*page + threadIdx.x;
    const int physical = ids[blockIdx.x]*page + threadIdx.x;
    dst[blockIdx.y*gridDim.x*page + logical] = src[blockIdx.y*stride + physical];
}

static __global__ void selected_tree_mask(const int32_t * desc, uint16_t * out, const int * ids) {
    const int row = ids[blockIdx.x]*page + int(threadIdx.x);
    const int query = int(blockIdx.y);
    out[(query*int(gridDim.x) + int(blockIdx.x))*page + int(threadIdx.x)] =
        muse38j::tree_mask_bits(desc, int(gridDim.y), row, query);
}

// A compact mask carries monotonically increasing physical row limits.
// When ids is null the output is an exact dense mask for a bounded slice.
static __global__ void causal_mask(const int32_t * limits, uint16_t * out, const int * ids) {
    const int start = ids ? ids[blockIdx.x]*page : int(blockIdx.x)*page;
    const int row = start + int(threadIdx.x);
    const int query = int(blockIdx.y);
    out[(query*int(gridDim.x) + int(blockIdx.x))*page + int(threadIdx.x)] =
        muse38i::causal_mask_bits(row, limits[query]);
}

static ggml_tensor fp16_mask(const ggml_tensor * dst, void * data, int rows, int queries) {
    ggml_tensor mask = {};
    mask.type = GGML_TYPE_F16;
    mask.buffer = dst->buffer;
    mask.data = data;
    mask.ne[0] = rows;
    mask.ne[1] = queries;
    mask.ne[2] = mask.ne[3] = 1;
    mask.nb[0] = sizeof(half);
    mask.nb[1] = size_t(rows)*sizeof(half);
    mask.nb[2] = mask.nb[3] = size_t(queries)*mask.nb[1];
    return mask;
}

static void causal_fallback(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // Replay exact dense causal attention for each disjoint query slice.
    // A single scratch mask is reused in stream order and the destination
    // slice covers complete, contiguous attention output rows.
    auto tile = *dst;
    auto q = *dst->src[0];
    const int n = int(dst->src[1]->ne[1]), queries = int(q.ne[1]);
    auto * data = static_cast<char *>(dst->data);
    int queries_per_mask = muse38i::fallback_queries;
    char * mask_tail = muse38kn_scratch::region(dst, size_t(n)*queries_per_mask*sizeof(uint16_t));
    if (!mask_tail) {
        queries_per_mask = 1;
        mask_tail = muse38kn_scratch::region(dst, size_t(n)*sizeof(uint16_t));
    }
    GGML_ASSERT(mask_tail);
    auto * mask_data = reinterpret_cast<uint16_t *>(mask_tail);
    const auto * limits = static_cast<const int32_t *>(dst->src[9]->data);
    tile.src[0] = &q;
    tile.src[9] = nullptr;
    // Keep the compact marker so muse_kv_space skips transfer staging.
    tile.op_params[4] = 0;
    static thread_local bool warned = false;
    if (!warned) {
        GGML_LOG_WARN("Muse 38i compact prefill is using dense fallback at %d KV rows\n", n);
        warned = true;
    }
    for (int at = 0; at < queries; at += queries_per_mask) {
        const int count = std::min(queries_per_mask, queries-at);
        causal_mask<<<dim3(n/page, count), page, 0, ctx.stream()>>>(limits + at, mask_data, nullptr);
        CUDA_CHECK(cudaGetLastError());
        auto mask = fp16_mask(dst, mask_data, n, count);
        q.data = static_cast<char *>(dst->src[0]->data) + size_t(at)*q.nb[1];
        q.ne[1] = count;
        tile.data = data + size_t(at)*tile.nb[2];
        tile.ne[2] = count;
        tile.nb[3] = count*tile.nb[2];
        tile.src[3] = &mask;
        GGML_ASSERT(muse_kv_direct_eligible(ctx.device, &tile));
        muse_kv_direct(ctx, &tile);
    }
}

static bool compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * operation, int cpu = 0) {
    int keep = budget(dst);
    dense_attention::evidence question;
    const bool causal = ggml_cuda_muse_38i_has_compact_mask(dst);
    const bool tree_mask = ggml_cuda_muse_38j_has_tree_mask(dst);
    if (muse38k::full_prefill() && !dense_attention::current.decode() &&
            !dense_attention::current.observe && !muse_observe::active) {
        return !cpu && operation == dst && muse_38j_dense_verify(ctx, dst, extra(dst));
    }
    if (!causal && dense_attention::current.request && !dst->src[5] &&
            muse_kv_is_mapped(dst->src[1]) && muse_kv_is_mapped(dst->src[2])) {
        // Width alone cannot distinguish a prompt tile from a long
        // speculative batch. A decode refresh must bypass prefill sparsity.
        if (dense_attention::current.decode() || (muse38kn::enabled(21) &&
                dense_attention::current.observe && dst->src[0]->ne[1] > muse38kn::question::narrow_rows)) keep = 0;
        if ((dense_attention::current.observe || dense_attention::capture_refresh()) && !muse_lc_reference) {
            bool handled = false;
            dense_attention::inspect(ctx, dst, dst == operation && cpu == 0 ? &handled : nullptr);
            if (dense_attention::current.observe) muse_lc_pages::record_question(ctx, dst->src[1]);
            if (handled) return true;
        } else if (dense_attention::current.sparse() && dst->src[0]->ne[1] <= muse_prefill_limit() &&
                dense_attention::current.rows < dst->src[1]->ne[1]) {
            question = dense_attention::inspect(ctx, dst);
            if (question.mass) keep = dense_attention::current.rows;
        }
    }
    const auto * src_k = dst->src[1], * src_v = dst->src[2], * src_m = dst->src[3];
    if (!keep || !muse_kv_is_mapped(src_k) || !muse_kv_is_mapped(src_v) ||
            ((causal || tree_mask) ? cpu != 0 || dst != operation || (causal && dense_attention::current.decode()) :
                !src_m || src_m->ne[2] != 1 || src_m->ne[3] != 1 || src_m->nb[0] != 2 ||
                src_m->ne[1] < dst->src[0]->ne[1] || src_m->nb[1]%2) ||
            src_k->nb[1] != src_v->nb[1] || src_k->nb[1]%16 ||
            src_k->nb[2] != src_v->nb[2] || src_k->nb[2]*2 != src_k->nb[1] ||
            (uintptr_t(src_k->data) | uintptr_t(src_v->data) | uintptr_t(dst->data))%16) return false;
    const int n = int(src_k->ne[1]);
    const int nq = int(dst->src[0]->ne[1]);
    const auto sparse_executed = [&] {
        dense_attention::record_sparse_execution(n, keep);
        return true;
    };
    static const int head = setting("MUSE_LC_SINKS", 4096);
    static const int tail = setting("MUSE_LC_TAIL", 8192);
    const int sinks = std::max(cpu, std::min(head, keep/4/page*page));
    const int recent = std::max(2048, std::min(tail, keep/2/page*page));
    if (cpu%page || sinks + recent >= keep || keep - cpu < 4096) return false;
    if (!muse_select::retained(src_k->data, sinks, n - recent, n)) {
        static const bool once = [] {
            GGML_LOG_INFO("Muse LC dense fallback for non-tail writes\n");
            return true;
        }();
        GGML_UNUSED(once);
        return false;
    }

    size_t mixed_offset = 0;
    const size_t workspace_bytes = extra(dst, &mixed_offset);
    auto * packed = muse38kn_scratch::region(dst, workspace_bytes);
    if (!packed) return false;
    void * mixed_scratch = mixed_offset ? packed + mixed_offset : nullptr;
    if (!causal && !tree_mask && muse_lc_heads_compact(ctx, dst, operation, keep, sinks, recent, question, cpu, mixed_scratch)) {
        return sparse_executed();
    }
    const int rows = keep - cpu;
    const int pitch = int(src_k->nb[1]);
    const int pages = rows/page;
    auto * packed_mask = reinterpret_cast<half *>(packed + 2*size_t(rows)*pitch);
    GGML_ASSERT(2*size_t(rows)*(pitch + nq) <= workspace_bytes);
    ggml_cuda_pool_alloc<int> chosen(ctx.pool(), keep/page);
    const auto main = ctx.stream();
    const auto hot_k = muse_lc_recent_view(src_k);
    const auto hot_v = muse_lc_recent_view(src_v);
    const auto * ids = chosen.get() + cpu/page;
    const bool paged = !causal && !cpu && dst == operation &&
        muse38j_paged::eligible(ctx, dst, tree_mask);
    const size_t paged_bytes = mixed_offset ? mixed_offset : workspace_bytes;
    const auto reused_keys = paged ? muse38j_paged::reserve_keys(dst, pages, packed, paged_bytes)
                                  : muse38j_paged::rerank_keys{};
    if (reused_keys.slots) {
        // A rank-cache hit can bypass reranking. Publish an empty map first.
        CUDA_CHECK(cudaMemsetAsync(reused_keys.slots, -1, size_t(n/page)*sizeof(int), main));
    }
    static thread_local int paged_checked[2][2] = {};
    int & checked_paged = paged_checked[nq == 16][tree_mask];
    const bool check_next = muse38kn::validate() && (muse38kn::enabled(25) || muse38kn::enabled(26));
    const bool compare_paged = paged && ((check_next || muse38k::validation()) ? checked_paged < 3 :
            (muse38j_paged::validation() && !checked_paged));
    std::vector<float> paged_output;

    // Prefix and tail are known before query scoring. Copy them while
    // the compute stream ranks historical pages, then join before MMA.
    ggml_fattn_kv_pipeline pipe;
    int start = 0, stop = pages;
    const auto stage_prefix_tail = [&] {
        if (!muse_kv_async_enabled()) return;
        pipe = ggml_fattn_kv_passes<muse_kv_block<16>>::pipeline(ctx);
        CUDA_CHECK(cudaEventRecord(pipe.consumed, main));
        CUDA_CHECK(cudaStreamWaitEvent(pipe.copy, pipe.consumed, 0));
        start = question.stored.kv ? 0 : (sinks - cpu)/page;
        stop -= recent/page;
        for (int i = 0; i < 2; ++i) {
            const auto * t = i ? src_v : src_k;
            char * out = packed + size_t(i)*rows*pitch;
            if (start) muse_lc_copy(t, out, cpu, sinks - cpu, pipe.copy);
            muse_lc_copy(t, out + size_t(rows - recent)*pitch, n - recent, recent, pipe.copy);
        }
        CUDA_CHECK(cudaEventRecord(pipe.ready, pipe.copy));
    };
    if (!paged) stage_prefix_tail();
    const int protect = question.mass ? (keep - recent - sinks)/page*dense_attention::settings().reserve/100 : 0;
    if (!muse_lc_select(ctx, dst, page, keep/page, recent/page, sinks/page, chosen.get(),
                question.mass, question.pages, protect, -1, 1.0f, &dense_attention::current,
                reused_keys, dense_attention::controller.evidence_epoch)) {
        if (pipe.copy) CUDA_CHECK(cudaStreamWaitEvent(main, pipe.ready, 0));
        return false;
    }
    muse_lc_pages::record_evidence(ctx, src_k, chosen.get(), sinks/page, (keep-recent)/page, sinks, n-recent);
    // An optional diagnostic after selection, independent of the prompt.
    // Limit synchronization and log volume to the first two decode steps.
    static const bool inspect = std::getenv("MUSE_LC_INSPECT") != nullptr;
    static thread_local int traced = 0;
    if (inspect && !muse_lc_reference && nq <= 8 && traced < 26) {
        std::vector<int> selected(keep/page);
        CUDA_CHECK(cudaMemcpyAsync(selected.data(), chosen.get(), selected.size()*sizeof(int), cudaMemcpyDeviceToHost, main));
        CUDA_CHECK(cudaStreamSynchronize(main));
        std::string indices;
        for (int index : selected) indices += " " + std::to_string(index);
        GGML_LOG_INFO("Muse LC pages %d %s nq=%d width=%d ids%s\n", traced++,
                src_k->view_src->name, nq, n, indices.c_str());
    }
    const auto * kdata = static_cast<const char *>(src_k->data);
    const auto * vdata = static_cast<const char *>(src_v->data);
    bool ran_paged = false;
    if (paged) {
        const muse38j_paged::bank_view fixed{question.stored.kv, question.stored.rows, question.stored.index};
        muse38j_paged::source source{kdata, vdata, ids, hot_k, hot_v, fixed};
        source.reranked = reused_keys;
        // Paged states and the packed fallback use the same reserved output tail.
        const size_t remaining = reused_keys.data ? size_t(reused_keys.data - packed) : paged_bytes;
        ran_paged = muse38j_paged::run(ctx, operation, source, pages, tree_mask, question.mass != nullptr,
            reinterpret_cast<float *>(packed), remaining);
        if (ran_paged) {
            static thread_local bool logged[2] = {};
            if (!logged[nq == 16]) {
                GGML_LOG_INFO("Muse 38j paged Q4_0 attention nq=%d nkv=%d selected=%d\n", nq, n, rows);
                logged[nq == 16] = true;
            }
            if (!compare_paged) return sparse_executed();
            paged_output = muse38j_paged::read_output(ctx, operation);
        } else {
            stage_prefix_tail();
        }
    }
    const dim3 blocks((stop - start)*(pitch/16), 2);
    bool validate_hit = false;
    if (ran_paged) {
        // Use the same selected IDs and the original mapped KV bytes for the reference.
        gather<false><<<dim3(pages*(pitch/16), 2), page, 0, main>>>(kdata, vdata, packed, {}, {}, ids, 0, rows, pitch, {});
        CUDA_CHECK(cudaGetLastError());
    } else if (!gather_historical(ctx, src_k, src_v, packed, hot_k, hot_v, ids, start, stop, rows,
                           pitch, question.stored, &validate_hit, question.mass != nullptr)) {
        if (question.stored.kv) {
            gather<true><<<blocks, page, 0, main>>>(
                kdata, vdata, packed, hot_k, hot_v, ids, start, rows, pitch, question.stored);
        } else {
            gather<false><<<blocks, page, 0, main>>>(kdata, vdata, packed, hot_k, hot_v, ids, start, rows, pitch, {});
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (causal) {
        const auto * limits = static_cast<const int32_t *>(dst->src[9]->data);
        causal_mask<<<dim3(pages, nq), page, 0, main>>>(limits, reinterpret_cast<uint16_t *>(packed_mask), ids);
        static thread_local unsigned reported = 0;
        const unsigned bit = n > 524288 ? 2u : 1u;
        if (!(reported & bit)) {
            GGML_LOG_INFO("Muse 38i compact causal prefill nq=%d nkv=%d selected=%d\n", nq, n, rows);
            reported |= bit;
        }
    } else if (tree_mask) {
        const auto * desc = static_cast<const int32_t *>(dst->src[9]->data);
        selected_tree_mask<<<dim3(pages, nq), page, 0, main>>>(desc, reinterpret_cast<uint16_t *>(packed_mask), ids);
    } else {
        gather_mask<<<dim3(pages, nq), page, 0, main>>>(static_cast<const half *>(src_m->data),
            packed_mask, ids, int(src_m->nb[1]/2));
    }
    CUDA_CHECK(cudaGetLastError());
    if (pipe.copy) CUDA_CHECK(cudaStreamWaitEvent(main, pipe.ready, 0));

    if (!ran_paged && question.mass && !question.stored.kv && !cpu && !muse_lc_pages::transfer_38i()) {
        dense_attention::populate(ctx, dst, rows, recent, packed, ids);
    }
    if (causal && muse38i::validate_mask() && !muse_lc_reference) {
        static thread_local bool checked[2] = {};
        const int bucket = n > 524288;
        if (!checked[bucket]) {
            std::vector<int> selected(pages), limits(nq);
            std::vector<uint16_t> binary_mask(size_t(nq)*rows);
            CUDA_CHECK(cudaMemcpyAsync(selected.data(), ids, selected.size()*sizeof(int), cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaMemcpyAsync(limits.data(), dst->src[9]->data, limits.size()*sizeof(int), cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaMemcpyAsync(binary_mask.data(), packed_mask, binary_mask.size()*sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaStreamSynchronize(main));
            for (int qi = 0; qi < nq; ++qi) {
                GGML_ASSERT(limits[qi] >= 0 && limits[qi] < n && (!qi || limits[qi] == limits[qi-1]+1));
                for (int i = 0; i < rows; ++i) {
                    const int physical = selected[i/page]*page + i%page;
                    GGML_ASSERT(physical >= 0 && physical < n);
                    GGML_ASSERT(binary_mask[size_t(qi)*rows + i] == (physical > limits[qi] ? 0xfc00u : 0u));
                }
            }
            GGML_LOG_INFO("Muse 38i validated %d compact causal mask rows at width %d\n", nq, n);
            checked[bucket] = true;
        }
    }
    if (tree_mask && muse38j::validate_tree_mask() && !muse_lc_reference) {
        static thread_local bool checked[2] = {};
        if (!checked[nq == 16]) {
            std::vector<int32_t> selected(pages), desc(muse38j::tree_mask_words(nq));
            std::vector<uint16_t> mask(size_t(nq)*rows);
            CUDA_CHECK(cudaMemcpyAsync(selected.data(), ids, selected.size()*sizeof(int32_t), cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaMemcpyAsync(desc.data(), dst->src[9]->data, desc.size()*sizeof(int32_t), cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaMemcpyAsync(mask.data(), packed_mask, mask.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaStreamSynchronize(main));
            for (int q = 0; q < nq; ++q) {
                for (int i = 0; i < rows; ++i) {
                    const int physical = selected[i/page]*page + i%page;
                    GGML_ASSERT(physical >= 0 && physical < n);
                    uint16_t expected = physical < desc[0] ? 0 : muse38j::tree_drop;
                    for (int node = 0; node <= q; ++node) {
                        if (desc[1+node] == physical && (uint32_t(desc[1+nq+q]) & (1u << node))) expected = 0;
                    }
                    GGML_ASSERT(mask[size_t(q)*rows+i] == expected);
                }
            }
            GGML_LOG_INFO("Muse 38j compact verification selected mask validated nq=%d nkv=%d selected=%d\n", nq, n, rows);
            checked[nq == 16] = true;
        }
    }
    if (!causal && !tree_mask && (validation() || muse_lc_pages::validate_transfer_38i()) && !muse_lc_reference) {
        static thread_local bool checked[6] = {};
        const int bucket = (question.stored.kv ? 3 : 0) + (nq > 8 ? 0 : nq == 8 ? 1 : 2);
        if (!checked[bucket] || validate_hit) {
            std::vector<int> index(keep/page);
            std::vector<char> copy(size_t(2)*rows*pitch);
            std::vector<uint16_t> mask(size_t(nq)*rows);
            std::vector<uint16_t> full(size_t(nq)*n);
            CUDA_CHECK(cudaMemcpyAsync(index.data(), chosen.get(), index.size()*sizeof(int), cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaMemcpyAsync(copy.data(), packed, copy.size(), cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaMemcpyAsync(mask.data(), packed_mask, mask.size()*2, cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaMemcpy2DAsync(full.data(), n*2, src_m->data, src_m->nb[1], n*2, nq, cudaMemcpyDeviceToHost, main));
            CUDA_CHECK(cudaStreamSynchronize(main));
            for (int i = 0; i < int(index.size()); ++i) {
                const int p = index[i];
                GGML_ASSERT(p >= 0 && p < n/page && (!i || p > index[i-1]));
                if (i < sinks/page) GGML_ASSERT(p == i);
                if (i >= (keep-recent)/page) GGML_ASSERT(p == (n-keep)/page+i);
                if (i < cpu/page) continue;
                const int at = i*page-cpu;
                for (int kv = 0; kv < 2; ++kv) {
                    const auto * src = static_cast<const char *>(dst->src[1+kv]->data);
                    GGML_ASSERT(!std::memcmp(copy.data()+size_t(kv*rows+at)*pitch,
                                            src+size_t(p)*page*pitch, page*pitch));
                }
                for (int q = 0; q < nq; ++q) {
                    GGML_ASSERT(!std::memcmp(mask.data()+size_t(q)*rows+at,
                                            full.data()+size_t(q)*n+p*page, page*2));
                }
            }
            GGML_LOG_INFO("Muse LC validated %d selected K/V rows and %d mask rows at width %d\n", rows, nq, n);
            checked[bucket] = true;
        }
    }

    auto op = *operation, k = *src_k, v = *src_v;
    auto m = (causal || tree_mask) ? fp16_mask(dst, packed_mask, rows, nq) : *src_m;
    for (auto * t : {&k, &v}) {
        t->data = packed + (t == &v ? size_t(rows)*pitch : 0);
        t->ne[1] = rows;
        t->nb[3] = size_t(rows)*pitch;
        t->view_src = nullptr;
        t->view_offs = 0;
    }
    m.data = packed_mask;
    m.ne[0] = rows;
    m.ne[1] = nq;
    m.nb[1] = rows*2;
    m.nb[2] = m.nb[3] = size_t(nq)*rows*2;
    m.view_src = nullptr;
    m.view_offs = 0;
    op.src[1] = &k;
    op.src[2] = &v;
    op.src[3] = &m;
    if (causal || tree_mask) {
        op.src[9] = nullptr;
        op.op_params[10] &= ~(muse38i::compact_mask_flag | muse38j::tree_mask_flag);
    }
    op.op_params[4] = 0;

    static thread_local unsigned int seen = 0;
    const unsigned int bit = 1u << ((n > 524288 ? 2 : n > 262144 ? 1 : 0)*2 + int(nq > 8));
    if (!muse_lc_reference && !(seen & bit)) {
        GGML_LOG_INFO("Muse LC sparse attention nq=%d nkv=%d keep=%d CPU=%d async=%d hot=%d\n",
            nq, n, keep, cpu, int(pipe.copy != nullptr), std::min(hot_k.rows, hot_v.rows));
        seen |= bit;
    }
    if (!ran_paged && !causal && !tree_mask && muse_compensate::apply(ctx, dst, &op, ids, rows, n, nq, cpu, mixed_scratch)) {
        return sparse_executed();
    }
    if (!ran_paged && mixed_scratch && muse_38g_mixed_attention(ctx, &op, src_k, src_v, ids, rows, mixed_scratch)) {
        return sparse_executed();
    }
    if (k.type == GGML_TYPE_Q4_0) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_Q4_0,GGML_TYPE_Q4_0>(ctx,&op);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>(ctx,&op);
    }
    if (ran_paged) {
        muse38j_paged::compare(ctx, operation, paged_output);
        ++checked_paged;
    }
    return sparse_executed();
}
} // namespace muse_lc
#endif
