#pragma once

#include "muse-38g-pages.cuh"
#include "muse-38j-paged-kernel.cuh"
#include "muse-38j-split.cuh"
#include "muse-38k-policy.h"
#include "muse-38l-kv-attention.cuh"
#include <utility>
#include "../muse-38kn.h"

#include <type_traits>

namespace muse38j_paged {

static bool enabled() {
    static const bool value = muse_lc_pages::option_38i("MUSE_38J") && muse_lc_pages::option_38i("MUSE_38J_PAGED");
    return value;
}

static bool validation() {
    static const bool value = muse_lc_pages::option_38i("MUSE_38J_VALIDATE");
    return value;
}

static bool eligible(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, bool tree_mask,
        bool full = false, bool prompt = false, bool fp32_direct = false) {
    if (!(enabled() || muse38j_split::enabled() ||
            (full && (tree_mask || dense_attention::adaptive_refresh_enabled() || fp32_direct))) ||
            muse_lc_reference || (!full && !dense_attention::current.sparse()) ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X) return false;
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    float max_bias = 0.0f, softcap = 0.0f;
    std::memcpy(&max_bias, dst->op_params + 1, sizeof(float));
    std::memcpy(&softcap, dst->op_params + 2, sizeof(float));
    if (prompt && (!full || tree_mask || dst->src[8] || !q->data || !k->data || !v->data || !dst->data ||
            (uintptr_t(k->data) | uintptr_t(v->data) | uintptr_t(dst->data))%16)) return false;
    const bool limits = prompt && ggml_cuda_muse_38i_has_compact_mask(dst);
    const bool wide_question = full && !tree_mask && dense_attention::current.observe && muse38kn::enabled(21);
    const bool size_ok = prompt ? q->ne[1] >= 8 && q->ne[1] <= 256 && q->ne[1]%8 == 0 :
            q->ne[1] == 8 || q->ne[1] == 16 ||
            (wide_question && q->ne[1] <= muse38kn::question::wide && q->ne[1] % queries_per_block == 0);
    if (!size_ok || q->ne[0] != width || q->type != GGML_TYPE_F32 ||
            q->ne[2] != kv_heads*heads_per_kv || q->ne[3] != 1 || q->nb[0] != sizeof(float) ||
            (q->nb[1] | q->nb[2] | uintptr_t(q->data))%sizeof(float2) ||
            k->type != GGML_TYPE_Q4_0 || v->type != GGML_TYPE_Q4_0 || k->ne[1] != v->ne[1] ||
            k->ne[0] != width || v->ne[0] != width || k->ne[2] != kv_heads || v->ne[2] != kv_heads ||
            k->ne[3] != 1 || v->ne[3] != 1 || k->nb[1] != pitch || v->nb[1] != pitch ||
            k->nb[2] != pitch/kv_heads || v->nb[2] != pitch/kv_heads ||
            (!tree_mask && !limits && (!mask || mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1])) ||
            dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] || max_bias != 0.0f || softcap != 0.0f ||
            dst->type != GGML_TYPE_F32 || dst->ne[0] != width || dst->ne[1] != q->ne[2] ||
            dst->ne[2] != q->ne[1] || dst->ne[3] != 1 || !ggml_is_contiguous(dst)) return false;
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    return capture == cudaStreamCaptureStatusNone;
}

constexpr int query16_bytes = 16*heads_per_kv*row_stride*sizeof(half2);

template<bool next>
static bool wide_tile(int device) {
    static thread_local int previous = -1;
    static thread_local bool available = false;
    if (previous == device) return available;
    previous = device;
    available = false;
    cudaFuncAttributes attr{};
    int limit = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    CUDA_CHECK(cudaFuncGetAttributes(&attr, attention<false,16,true,next>));
    if (attr.maxThreadsPerBlock < 512 || attr.sharedSizeBytes + query16_bytes > size_t(limit)) return false;
    const auto err = cudaFuncSetAttribute(attention<false,16,true,next>, cudaFuncAttributeMaxDynamicSharedMemorySize, query16_bytes);
    if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
        (void) cudaGetLastError();
        return false;
    }
    CUDA_CHECK(err);
    available = true;
    return true;
}

static constexpr int requested_slots(int pages) {
    return std::min(muse38j_split::max_slots/2, (pages + 1)/2);
}

static rerank_keys reserve_keys(const ggml_tensor * output, int selected, char * scratch, size_t bytes) {
    const auto opt = muse38k::settings();
    const int pages = int(output->src[1]->ne[1]/page);
    if (!muse38kn::enabled(25) || (!opt.rerank && !opt.span) || pages < 1 || pages > 4096 ||
            uintptr_t(scratch)%16 || !scratch) return {};

    const size_t words = size_t(output->ne[1])*output->ne[2]*(output->ne[0] + 2);
    const int requested = requested_slots(selected);
    // Preserve both split and single-stream slot counts in the remaining scratch.
    const int slots = std::max(2*muse38j_split::fit_slots(bytes, words, requested, 2),
                              muse38j_split::fit_slots(bytes, words, requested, 1));
    const size_t used = size_t(slots)*words*sizeof(float);
    const size_t index_bytes = (size_t(pages)*sizeof(int) + 15) & ~size_t(15);
    const size_t limit = bytes & ~size_t(15);
    if (limit <= used + index_bytes) return {};
    constexpr size_t key_page = size_t(page)*pitch;
    const int capacity = int(std::min(size_t(muse38k::capacity), (limit - used - index_bytes)/key_page));
    if (capacity == 0) return {};

    auto * index = reinterpret_cast<int *>(scratch + limit - index_bytes);
    auto * data = reinterpret_cast<char *>(index) - capacity*key_page;
    return {data, index, capacity};
}

static bool run(ggml_backend_cuda_context & ctx, ggml_tensor * output, source src,
        int pages, bool tree_mask, bool question, float * states, size_t scratch_bytes) {
    const size_t words_per_slot = size_t(output->ne[1])*output->ne[2]*(output->ne[0] + 2);
    const int requested = requested_slots(pages);
    const int split_slots = muse38j_split::fit_slots(scratch_bytes, words_per_slot, requested, 2);
    const bool split = muse38j_split::can_launch(ctx, output, split_slots);
    const int slots = split ? split_slots : muse38j_split::fit_slots(scratch_bytes, words_per_slot, requested, 1);
    if (slots == 0 || (!split && !enabled())) return false;

    const auto * q = output->src[0], * mask = output->src[3];
    input in{static_cast<const char *>(q->data), q->nb[1], q->nb[2],
        mask ? static_cast<const half *>(mask->data) : nullptr, mask ? int(mask->nb[1]/sizeof(half)) : 0,
        tree_mask ? static_cast<const int32_t *>(output->src[9]->data) : nullptr, int(q->ne[1]), 0.0f};
    std::memcpy(&in.scale, output->op_params, sizeof(float));

    const size_t state_bytes = words_per_slot*sizeof(float)*slots*(split ? 2 : 1);
    const size_t plan_bytes = 2*pages*sizeof(page_item) + 2*slots*sizeof(int);
    if (split && muse38kn::enabled(26) && plan_bytes <= scratch_bytes - state_bytes) {
        auto * items = reinterpret_cast<page_item *>(reinterpret_cast<char *>(states) + state_bytes);
        src.partitions = {items, reinterpret_cast<int *>(items + 2*pages)};
    }
    // Retain the parent's bank fill mode, including its partition assignment.
    const bool fused = muse38k::fused() && question && muse_lc_pages::transfer_38i() &&
        (in.queries == 8 || wide_tile<false>(ctx.device));
    if (fused && in.queries == 16 && (src.reranked.data || src.partitions.items) && !wide_tile<true>(ctx.device)) {
        src.reranked = {};
        src.partitions = {};
    }
    const bool next = src.reranked.data || src.partitions.items;
    const auto stream = ctx.stream();
    const auto execute = [&](const muse_lc_pages::page_move * moves, muse_lc_pages::bank_view historical) {
        src.moves = moves;
        src.historical = {historical.data, historical.slots*page, nullptr};
        const bool mirror = tree_mask && muse38l_kv::supported(ctx.device);
        if (moves && (!fused || mirror)) {
            if (src.reranked.data) fill_bank<true><<<dim3(pages, 2), 128, 0, stream>>>(src);
            else fill_bank<<<dim3(pages, 2), 128, 0, stream>>>(src);
            CUDA_CHECK(cudaGetLastError());
        }
        if (tree_mask && muse38l_kv::run(ctx, output, src, in, pages, slots, states, scratch_bytes)) return;
        if (src.partitions.items) {
            prepare_partitions<<<1, (slots+31)/32*32, 0, stream>>>(src, pages, slots, fused);
            CUDA_CHECK(cudaGetLastError());
        }
        const auto launch = [&](cudaStream_t lane, muse38j_split::partition part, float * out_states) {
            const auto dispatch = [&](auto optimized) {
                constexpr bool fast = decltype(optimized)::value;
                if (fused && in.queries == 16) {
                    attention<false,16,true,fast><<<dim3(slots,1,kv_heads),dim3(32,16),query16_bytes,lane>>>(
                            src, in, pages, part, out_states);
                } else if (fused) {
                    attention<false,8,true,fast><<<dim3(slots,1,kv_heads),dim3(32,8),0,lane>>>(
                            src, in, pages, part, out_states);
                } else {
                    attention<false,queries_per_block,false,fast><<<dim3(slots, in.queries/queries_per_block, kv_heads),
                                dim3(32, queries_per_block), 0, lane>>>(src, in, pages, part, out_states);
                }
            };
            if (next) dispatch(std::true_type{});
            else dispatch(std::false_type{});
            CUDA_CHECK(cudaGetLastError());
        };
        if (fused && muse38k::validation()) {
            static thread_local bool seen[2][2][2] = {};
            auto & reported = seen[in.queries == 16][moves != nullptr][tree_mask];
            if (!reported) GGML_LOG_INFO("Muse 38k fused tile width=%d bank=%d split=%d tree=%d\n",
                    in.queries, int(moves != nullptr), int(split), int(tree_mask));
            reported = true;
        }
        static thread_local bool announced_reuse = false, announced_partition = false;
        if (src.reranked.data && !announced_reuse) {
            GGML_LOG_INFO("Muse 38k-next rerank key reuse eligible, capacity %d pages\n", src.reranked.capacity);
            announced_reuse = true;
        }
        if (src.partitions.items && !announced_partition) {
            GGML_LOG_INFO("Muse 38k-next compact split pages active, %d slots per partition\n", slots);
            announced_partition = true;
        }
        if (split) {
            muse38j_split::launch(ctx, output, slots, states, launch);
        } else {
            launch(stream, muse38j_split::partition::all, states);
            muse38j_split::launch_merge(ctx, output, states, slots);
        }
    };
    if (!muse_lc_pages::with_bank(ctx, output->src[1], output->src[2], src.hot_k, src.hot_v,
            src.ids, 0, pages, execute, nullptr, question)) {
        execute(nullptr, {});
    }
    return true;
}

static std::vector<float> read_output(ggml_backend_cuda_context & ctx, const ggml_tensor * output) {
    const size_t bytes = ggml_nbytes(output);
    std::vector<float> values(bytes/sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(values.data(), output->data, bytes, cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    return values;
}

static void compare(ggml_backend_cuda_context & ctx, const ggml_tensor * output, const std::vector<float> & actual) {
    const auto ref = read_output(ctx, output);
    double diff = 0.0, norm = 0.0, peak = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(ref[i]) - actual[i];
        GGML_ASSERT(std::isfinite(d));
        diff += d*d;
        norm += double(ref[i])*ref[i];
        peak = std::max(peak, std::abs(d));
    }
    const double rel = std::sqrt(diff/std::max(norm, 1e-30));
    GGML_LOG_INFO("Muse 38j paged Q4_0 validation nq=%lld nkv=%lld relative_L2=%.8g peak=%.8g reference=mapped\n",
            (long long)output->ne[2], (long long)output->src[1]->ne[1], rel, peak);
    GGML_ASSERT(rel < 0.05 || peak < 0.0002);
    CUDA_CHECK(cudaMemcpyAsync(output->data, actual.data(), ggml_nbytes(output), cudaMemcpyHostToDevice, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
}

} // namespace muse38j_paged

// Full mapped verification uses the same FP32 value numerator as sparse
// attention. A legacy half accumulator can drift even on a constant value
// head once a partition spans thousands of near-uniform keys. Process every
// physical page once, carry unnormalized states across strips, then merge.
// The staging area is the existing dense output tail, shared with the sparse
// path. No per-round or context-sized allocation is introduced.
static bool muse_38j_dense_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst, size_t prompt_bytes = 0) {
    using namespace muse38j_paged;
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const bool tree = ggml_cuda_muse_38j_has_tree_mask(dst);
    const auto & phase = dense_attention::current;
    const bool prompt = prompt_bytes != 0;
    const bool limits = prompt && ggml_cuda_muse_38i_has_compact_mask(dst);
    if (prompt && (!muse38k::full_prefill() || muse_observe::active || tree || phase.decode() ||
            phase.observe || dense_attention::capture_refresh() || muse_kv_direct_mode() != 10)) return false;
    // A full interleaved copy feeds the half accumulator in the older
    // kernel. A long run of equal-value rows can exceed its usable precision.
    const bool fp32_direct = !prompt && !tree && !phase.observe && !dense_attention::capture_refresh() &&
        !muse_observe::active && q && k && v && k->type == GGML_TYPE_Q4_0 &&
        (q->ne[1] == 8 || q->ne[1] == 16) && muse38kn_scratch::shared(dst) && muse_kv_both(dst);
    if ((!fp32_direct && !prompt && (!phase.request || (!phase.decode() && !phase.observe))) ||
            !q || !k || !v || k->ne[1] <= 65536 || k->ne[1] > 1048576 ||
            k->ne[1]%page || !muse_kv_is_mapped(k) || !muse_kv_is_mapped(v) ||
            (k->view_src && k->view_src->data != k->data) || (v->view_src && v->view_src->data != v->data) ||
            ((limits || tree) && (!dst->src[9] || !dst->src[9]->data || mask)) ||
            (!limits && !tree && (!mask || !mask->data || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 ||
                mask->ne[3] != 1 || mask->nb[0] != sizeof(half) ||
                (uintptr_t(mask->data) | mask->nb[1])%sizeof(half) || mask->nb[1]/sizeof(half) > INT_MAX)) ||
            !muse38j_paged::eligible(ctx, dst, tree, true, prompt, fp32_direct)) return false;

    const int n = int(k->ne[1]);
    const int queries = int(q->ne[1]);
    const size_t bytes = prompt ? prompt_bytes : muse_kv_extra(dst);
    const size_t slot_bytes = size_t(queries)*kv_heads*heads_per_kv*(width+2)*sizeof(float);
    const int slots = std::min(prompt ? 64 : 48, int(bytes/(3*slot_bytes)));
    const bool overlap = !prompt && muse38kn::enabled(28) && muse_kv_async_enabled();
    const size_t state_bytes = slot_bytes*slots;
    const size_t pair_bytes = size_t(2)*pitch*page;
    auto plan = muse38kn::question::staging(bytes-state_bytes, pair_bytes, n/page, muse_kv_async_enabled(), overlap);
    auto & resources = *ctx.internal_async;
    if (plan.buffers == 3) {
        const auto allocate = [](cudaEvent_t & handle) {
            if (handle) return true;
            if (cudaEventCreateWithFlags(&handle, cudaEventDisableTiming) == cudaSuccess) return true;
            handle = nullptr;
            (void) cudaGetLastError();
            return false;
        };
        for (int slot = 0; slot < plan.buffers; ++slot) {
            if (!allocate(resources.muse_38kn_kv_ready[slot]) || !allocate(resources.muse_38kn_kv_consumed[slot])) {
                plan = muse38kn::question::staging(bytes-state_bytes, pair_bytes, n/page, true, false);
                break;
            }
        }
    }
    const int buffers = plan.buffers;
    const int strip_pages = plan.pages;
    if (slots < 1 || strip_pages < 1) return false;
    const int capacity = strip_pages*page;
    const int strips = (n+capacity-1)/capacity;
    auto * tail = muse38kn_scratch::region(dst, bytes);
    if (!tail || uintptr_t(tail) % alignof(uint4)) return false;
    auto * states = reinterpret_cast<float *>(tail);
    auto * staging = tail + state_bytes;
    const size_t span = size_t(capacity)*pitch;
    GGML_ASSERT(state_bytes + 2*buffers*span <= bytes && slots <= muse38j_split::max_slots);
    input in{static_cast<const char *>(q->data), q->nb[1], q->nb[2],
        mask ? static_cast<const half *>(mask->data) : nullptr, mask ? int(mask->nb[1]/sizeof(half)) : 0,
        tree ? static_cast<const int32_t *>(dst->src[9]->data) : nullptr, queries, 0.f};
    if (limits) in.limits = static_cast<const int32_t *>(dst->src[9]->data);
    std::memcpy(&in.scale, dst->op_params, sizeof(float));

    const auto main = ctx.stream();
    const auto pipe = buffers > 1 ?
        ggml_fattn_kv_passes<muse_kv_block<16>>::pipeline(ctx) : ggml_fattn_kv_pipeline{};
    const auto copy = pipe.copy ? pipe.copy : main;
    const auto hot_k = overlap ? muse_lc_recent_view(k) : muse_lc_recent_range{};
    const auto hot_v = overlap ? muse_lc_recent_view(v) : muse_lc_recent_range{};
    const auto device_rows = [&](muse_lc_recent_range hot, int begin, int count) {
        return muse38kn::question::resident(hot.prefix, hot.prefix_end, hot.data,
                hot.rows, hot.first, hot.end, begin, count, pitch);
    };
    const auto direct = [&](int index) {
        const int begin = index*capacity;
        const int count = std::min(capacity, n-begin);
        const char * d_k = device_rows(hot_k, begin, count);
        const char * d_v = device_rows(hot_v, begin, count);
        return d_k && d_v ? std::pair{d_k, d_v} : std::pair<const char *, const char *>{};
    };
    const auto stage = [&](int index, cudaEvent_t ready) {
        const int begin = index*capacity;
        const int count = std::min(capacity, n-begin);
        char * base = staging + size_t(index%buffers)*2*span;
        muse_lc_copy(k, base, begin, count, copy);
        muse_lc_copy(v, base+span, begin, count, copy);
        if (ready) CUDA_CHECK(cudaEventRecord(ready, copy));
    };
    const auto compute = [&](int index, const char * keys, const char * values) {
        if (muse_observe::active) {
            muse_observe::stage(k, {keys, 1, index, capacity, page}, strips, main);
        }
        const source src{keys, values, nullptr, {}, {}, {}};
        in.row_base = index*capacity;
        const int pages = std::min(capacity, n-in.row_base)/page;
        attention<true><<<dim3(slots, queries/queries_per_block, kv_heads), dim3(32, queries_per_block), 0, main>>>(
                src, in, pages, muse38j_split::partition::all, states);
        CUDA_CHECK(cudaGetLastError());
    };
    if (pipe.copy) {
        // Wait for SET_ROWS writes and preceding output-tail users.
        CUDA_CHECK(cudaEventRecord(pipe.consumed, main));
        CUDA_CHECK(cudaStreamWaitEvent(copy, pipe.consumed, 0));
    }
    int direct_strips = 0;
    if (buffers == 3) {
        // Each copy slot has its own event pair. Reuse waits until both
        // observation and attention have consumed that slot on the main stream.
        muse38kn::question::triple_strips(strips,
                [&](int index) { return direct(index).first != nullptr; },
                [&](int index, int slot, bool wait) {
                    if (wait) CUDA_CHECK(cudaStreamWaitEvent(copy, resources.muse_38kn_kv_consumed[slot], 0));
                    stage(index, resources.muse_38kn_kv_ready[slot]);
                },
                [&](int index, int slot, bool resident_strip) {
                    if (resident_strip) {
                        const auto d = direct(index);
                        compute(index, d.first, d.second);
                        ++direct_strips;
                    } else {
                        CUDA_CHECK(cudaStreamWaitEvent(main, resources.muse_38kn_kv_ready[slot], 0));
                        const char * base = staging + size_t(slot)*2*span;
                        compute(index, base, base+span);
                        CUDA_CHECK(cudaEventRecord(resources.muse_38kn_kv_consumed[slot], main));
                    }
                });
    } else {
        if (pipe.copy && !direct(0).first) stage(0, pipe.ready);
        for (int i = 0; i < strips; ++i) {
            const auto d = direct(i);
            if (pipe.copy) {
                if (!d.first) CUDA_CHECK(cudaStreamWaitEvent(main, pipe.ready, 0));
                if (i+1 < strips && !direct(i+1).first) {
                    CUDA_CHECK(cudaEventRecord(pipe.consumed, main));
                    CUDA_CHECK(cudaStreamWaitEvent(copy, pipe.consumed, 0));
                    stage(i+1, pipe.ready);
                }
            } else if (!d.first) {
                stage(i, nullptr);
            }
            const char * base = staging + size_t(i%buffers)*2*span;
            if (d.first) ++direct_strips;
            compute(i, d.first ? d.first : base, d.first ? d.second : base+span);
        }
    }
    const bool wide_question = !prompt && phase.observe && queries > muse38kn::question::narrow_rows && muse38kn::enabled(21);
    if ((wide_question || overlap) && muse38kn::validate()) {
        static thread_local bool checked[2][2][2] = {};
        auto & seen = checked[wide_question][buffers == 3][direct_strips > 0];
        if (!seen) {
            GGML_LOG_INFO("Muse 38k-next dense KV nq=%d nkv=%d question=%d buffers=%d direct=%d strips=%d\n",
                    queries, n, int(wide_question), buffers, direct_strips, strips);
            seen = true;
        }
    }
    if (prompt || wide_question) {
        // 38j's verifier host wrapper is restricted to width 8/16.
        // Its merge kernel itself supports every complete output row.
        muse38j_split::merge<<<queries*kv_heads*heads_per_kv, width, 0, main>>>(
                states, static_cast<float *>(dst->data), width, slots);
        CUDA_CHECK(cudaGetLastError());
        if (prompt && muse38k::validation()) {
            static thread_local bool seen[2] = {};
            if (!seen[limits]) GGML_LOG_INFO("Muse 38k full prompt nq=%d nkv=%d compact=%d strips=%d\n",
                    queries,n,int(limits),strips);
            seen[limits] = true;
        }
        return true;
    }
    muse38j_split::launch_merge(ctx, dst, states, slots);
    if (fp32_direct && muse38kn::validate()) {
        static thread_local bool reported[2] = {};
        if (!reported[queries == 16]) {
            GGML_LOG_INFO("Muse 38k-next FP32 direct Q4 KV active nq=%d nkv=%d\n", queries, n);
            reported[queries == 16] = true;
        }
    }
    if (muse38j_paged::validation()) {
        static thread_local bool logged[2][2]{};
        auto & flag = logged[queries == 16][tree];
        if (!flag) {
            GGML_LOG_INFO("Muse 38j dense verification FP32 nq=%d nkv=%d compact=%d strips=%d slots=%d buffers=%d\n",
                          queries, n, int(tree), strips, slots, buffers);
            flag = true;
        }
    }
    return true;
}
