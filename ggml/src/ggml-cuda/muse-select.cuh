#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "../muse-fastpp.h"
#include "dense-attention-policy.h"
#include "muse-38i-selection.cuh"
#include "muse-38kn-select.cuh"
#include "muse-38k-route.cuh"

namespace muse_select {

constexpr int max_pages = 4096;
constexpr int heads = 2;
constexpr int width = 128;
constexpr int features = heads*width;

struct record {
    const void * base;
    int device;
    int page_rows;
    std::vector<uint8_t> valid;
    half2 * bounds = nullptr;
    cudaEvent_t done = nullptr;
    // Bitset of the first global layer's reserved pages for the current
    // write. No pointers or selected rows are shared between contexts.
    unsigned * exported = nullptr;
    int shared_pages = 0;
    int shared_recent = 0;
    int shared_sinks = 0;
    int shared_reserve = 0;
    muse_selection::cycle selection;
    muse_selection::device_state * candidates = nullptr;
    bool allocation_attempted = false;
    muse38kn_selection::cycle exact_cycle;
    muse38kn_selection::cuda_state * exact = nullptr;
    bool exact_attempted = false;
};

struct term_priority {
    int32_t ids[16];
    int count;
};

struct update {
    int first;
    int end;
    const void * primary;
    term_priority terms;
};

static std::mutex mutex;
static std::vector<record> records;
static std::unordered_map<const void *, update> writes;
static thread_local uint64_t selection_epoch = 0;

static bool reuse_enabled() {
    static const bool on = [] {
        const auto * mode = std::getenv("MUSE_38I");
        const auto * reuse = std::getenv("MUSE_38I_REUSE");
        return mode && reuse && !std::strcmp(mode, "1") && !std::strcmp(reuse, "1") &&
                muse_gsq_fastpp();
    }();
    return on;
}

static void set_terms(const void * base, const int32_t * pages, int count) {
    if (!base || !pages || count <= 0) return;
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = writes.find(base);
    if (it == writes.end() || it->second.primary != base) return;
    auto & terms = it->second.terms;
    terms.count = std::min(count, 16);
    std::copy_n(pages, terms.count, terms.ids);
}

static __global__ void promote(uint64_t * novelty, term_priority terms, int first, int stop) {
    if (int(threadIdx.x) >= terms.count) return;
    const int p = terms.ids[threadIdx.x];
    if (p >= first && p < stop) novelty[p] = (uint64_t(0xffffffffu) << 32) | uint32_t(p);
}

static bool retained(const void * base, int prefix, int tail_begin, int n) {
    const std::lock_guard<std::mutex> lock(mutex);
    const auto it = writes.find(base);
    if (it == writes.end()) return false;
    const auto & range = it->second;
    // A non-contiguous slot reuse can place current queries in the middle
    // of the cache. Fall back to all rows in that case.
    return range.first >= 0 && range.end <= n &&
        (range.end <= prefix || range.first >= tail_begin);
}

static bool mapped(const ggml_tensor * tensor) {
    if (!tensor || !tensor->buffer) {
        return false;
    }
    const char * name = ggml_backend_buffer_name(tensor->buffer);
    return name && std::strcmp(name, "CUDA0_Mapped_KV") == 0;
}

static void invalidate(const void * base, int first, int count, const void * primary) {
    if (!base || count == 0) {
        return;
    }
    const std::lock_guard<std::mutex> lock(mutex);
    if (count > 0) {
        writes[base] = {first, first+count, primary, {}};
    } else {
        writes.erase(base);
    }
    for (record & entry : records) {
        if (entry.base != base) {
            continue;
        }
        entry.shared_pages = 0;
        entry.selection.dirty(first, count);
        entry.exact_cycle.dirty(first, count, entry.page_rows);
        if (count < 0) {
            std::fill(entry.valid.begin(), entry.valid.end(), 0);
        } else {
            const int begin = std::max(0, first/entry.page_rows);
            const int end = int(std::min<int64_t>(entry.valid.size(),
                    (int64_t(first) + count + entry.page_rows - 1)/entry.page_rows));
            if (begin < end) {
                std::fill(entry.valid.begin() + begin, entry.valid.begin() + end, 0);
            }
        }
        return;
    }
}

static void release(const void * start, size_t size) {
    if (!start || !size) {
        return;
    }
    const auto first = reinterpret_cast<uintptr_t>(start);
    const std::lock_guard<std::mutex> lock(mutex);
    for (auto it = writes.begin(); it != writes.end();) {
        const auto address = reinterpret_cast<uintptr_t>(it->first);
        if (address >= first && address-first < size) it = writes.erase(it);
        else ++it;
    }
    for (auto it = records.begin(); it != records.end();) {
        const auto address = reinterpret_cast<uintptr_t>(it->base);
        if (address < first || address - first >= size) {
            ++it;
            continue;
        }
        if (it->done) {
            ggml_cuda_set_device(it->device);
            CUDA_CHECK(cudaEventSynchronize(it->done));
            CUDA_CHECK(cudaEventDestroy(it->done));
            CUDA_CHECK(cudaFree(it->bounds));
            if (it->candidates) CUDA_CHECK(cudaFree(it->candidates));
            if (it->exact) CUDA_CHECK(cudaFree(it->exact));
        }
        it = records.erase(it);
    }
}

template<int bytes>
static __device__ __forceinline__ float key_component(const muse_kv_block<bytes> * row, int dim) {
    const auto & block = row[dim/32];
    const int lane = dim%32;
    const float scale = __half2float(block.d);
    int value;
    if constexpr (bytes == 16) {
        value = ((block.words[lane%16/2] >> (8*(lane&1) + 4*(lane/16))) & 15) - 8;
    } else {
        value = int(int8_t((block.words[lane/2] >> (8*(lane&1))) & 255));
    }
    // Match the precision of the packed MMA K/V tile loader.
    const float key = __half2float(__float2half_rn(scale*value));
    return isfinite(key) ? key : 0.0f;
}

template<int bytes>
static __global__ void summarize(const muse_kv_block<bytes> * keys, half2 * bounds, int first, int page_rows) {
    constexpr int blocks_per_row = features/32;
    const int page = first + blockIdx.x;
    const int dim = threadIdx.x;
    const auto * rows = keys + int64_t(page)*page_rows*blocks_per_row;
    float lo = CUDART_INF_F;
    float hi = -CUDART_INF_F;
    for (int row = 0; row < page_rows; ++row) {
        const float x = key_component(rows + row*blocks_per_row, dim);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    bounds[page*features + dim] = __floats2half2_rn(lo, hi);
}

template<bool grouped = false, bool channels = false>
static __global__ void score(const half2 * bounds, const float * queries,
        int head_stride, int recent, int sinks,
        int n_pages, float alpha, bool normalize, uint64_t * scores, uint64_t * novelty, int selected_group = 0,
        const muse_selection::device_state * candidates = nullptr, int stripe = 0,
        muse38k::channels * extra = nullptr, const int * skip = nullptr) {
    if (skip && *skip) return;
    const int page = blockIdx.x;
    if (page < sinks || page >= n_pages - recent) {
        if (threadIdx.x == 0) {
            scores[page] = (uint64_t(0xffffffffu) << 32) | uint32_t(page);
            if (novelty) novelty[page] = 0;
        }
        return;
    }

    if constexpr (!grouped) {
        if (candidates && candidates->reuse &&
                !muse_selection::candidate(page, stripe, candidates->pages[page/32])) {
            if (!threadIdx.x) {
                scores[page] = 0;
                if constexpr (channels) extra[page] = {};
            }
            return;
        }
    }

    constexpr int warps = 4;
    constexpr int query_heads = 32;
    constexpr int heads_per_group = query_heads/heads;
    __shared__ half2 page_bounds[features];
    __shared__ float warp_scores[warps];
    for (int i = threadIdx.x; i < features; i += blockDim.x) {
        page_bounds[i] = bounds[page*features + i];
    }
    __syncthreads();

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    // Retain a fraction of historically distinctive pages even when the
    // first token of a microbatch is a poor proxy for the following query.
    // Only compare fully historical pages. Never inspect a future query.
    if (novelty) {
        const int left = max(sinks, page-1);
        const int right = min(n_pages-recent-1, page+1);
        float diff = 0.0f;
        for (int i = threadIdx.x; i < features; i += blockDim.x) {
            const float2 b = __half22float2(page_bounds[i]);
            const float2 l = __half22float2(bounds[(left == page ? right : left)*features + i]);
            const float2 r = __half22float2(bounds[(right == page ? left : right)*features + i]);
            const float lo = fminf(l.x, r.x);
            const float hi = fmaxf(l.y, r.y);
            const float neg = fmaxf(0.0f, lo - b.x);
            const float pos = fmaxf(0.0f, b.y - hi);
            // Normalize by the enclosing range to bound every feature and
            // avoid letting one low-variance dimension dominate the score.
            const float span = fmaxf(1e-5f, hi - lo + neg + pos);
            diff += (neg*neg + pos*pos)/(span*span);
        }
#pragma unroll
        for (int offset = 16; offset; offset /= 2) {
            diff += __shfl_down_sync(0xffffffffu, diff, offset);
        }
        if (!lane) warp_scores[warp] = diff;
        __syncthreads();
        if (!threadIdx.x) {
            for (int w = 1; w < warps; ++w) diff += warp_scores[w];
            novelty[page] = (uint64_t(__float_as_uint(diff)+1u) << 32) | uint32_t(page);
        }
        __syncthreads();
    }
    float best = -CUDART_INF_F;
    float upper[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float middle[2] = {-CUDART_INF_F, -CUDART_INF_F};
    [[maybe_unused]] __shared__ muse38k::channels partial[warps];
    // All current queries descend from row zero. Later draft or prompt
    // tokens must not influence the historical pages seen by that row.
    const int first_head = grouped ? selected_group*heads_per_group : 0;
    const int last_head = grouped ? first_head+heads_per_group : query_heads;
    for (int head = first_head + warp; head < last_head; head += warps) {
        const auto * query = queries + head*head_stride;
        const int group = head/heads_per_group;
        float estimate = 0.0f;
        [[maybe_unused]] float midpoint = 0.0f;
        float magnitude = 0.0f;
#pragma unroll
        for (int i = lane; i < width; i += 32) {
            const float2 limits = __half22float2(page_bounds[group*width + i]);
            const float q = query[i];
            const float center = 0.5f*(limits.x + limits.y);
            const float radius = 0.5f*(limits.y - limits.x);
            estimate += q*center + fabsf(q)*radius*alpha;
            if constexpr (channels) midpoint += q*center;
            if (normalize) {
                magnitude += fabsf(q);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            estimate += __shfl_down_sync(0xffffffffu, estimate, offset);
            if constexpr (channels) midpoint += __shfl_down_sync(0xffffffffu, midpoint, offset);
            if (normalize) {
                magnitude += __shfl_down_sync(0xffffffffu, magnitude, offset);
            }
        }
        if (lane == 0) {
            const float value = normalize ? estimate/fmaxf(magnitude, 1e-8f) : estimate;
            best = fmaxf(best, value);
            if constexpr (channels) {
                upper[group] = fmaxf(upper[group], value);
                middle[group] = fmaxf(middle[group], midpoint/fmaxf(magnitude, 1e-8f));
            }
        }
    }

    if (lane == 0) {
        warp_scores[warp] = best;
        if constexpr (channels) {
            for (int g = 0; g < 2; ++g) {
                partial[warp].upper[g] = muse38k::sortable(upper[g]);
                partial[warp].middle[g] = muse38k::sortable(middle[g]);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < warps; ++i) {
            best = fmaxf(best, warp_scores[i]);
        }
        if constexpr (channels) {
            auto row = partial[0];
            for (int w = 1; w < warps; ++w) {
                for (int g = 0; g < 2; ++g) {
                    row.upper[g] = max(row.upper[g], partial[w].upper[g]);
                    row.middle[g] = max(row.middle[g], partial[w].middle[g]);
                }
            }
            extra[page] = row;
        }
        const uint32_t bits = __float_as_uint(best);
        const uint32_t ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
        // Resolve exact score ties toward newer physical pages.
        scores[page] = (uint64_t(ordered) << 32) | uint32_t(page);
    }
}

static __device__ __forceinline__ float decode_score(unsigned ordered) {
    return __uint_as_float(ordered ^ ((ordered & 0x80000000u) ? 0x80000000u : 0xffffffffu));
}

struct max_score_op {
    __device__ __forceinline__ unsigned operator()(unsigned a, unsigned b) const { return max(a, b); }
};

template<int items, bool use_evidence = false, bool adaptive_heads = false>
static __global__ void select_sorted(const uint64_t * scores, int32_t * out, int n_pages, int take,
        const uint64_t * novelty, int reserve, const unsigned * inherited, unsigned * exported,
        const float * evidence = nullptr, int evidence_stop = 0, int sinks = 0,
        float target_mass = 1.0f, float qk_scale = 1.0f, float logit_softcap = 0.0f,
        const muse38kn_selection::cuda_state * exact = nullptr) {
    if (exact && exact->skip) {
        if (int(threadIdx.x) < take) out[threadIdx.x] = exact->ids[threadIdx.x];
        return;
    }
    constexpr int threads = 256;
    using sort_t = cub::BlockRadixSort<uint64_t, threads, items>;
    using scan_t = cub::BlockScan<int, threads>;
    using mass_scan_t = cub::BlockScan<float, threads>;
    using reduce_t = cub::BlockReduce<unsigned, threads>;
    __shared__ union {
        typename sort_t::TempStorage sort;
        typename scan_t::TempStorage scan;
        typename mass_scan_t::TempStorage mass_scan;
        typename reduce_t::TempStorage reduce;
    } scratch;
    __shared__ unsigned flags[threads*items/32];
    __shared__ unsigned best_score;
    __shared__ unsigned protected_count;
    __shared__ float total_mass;

    uint64_t keys[items];
    if (use_evidence || novelty) {
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const int page = threadIdx.x*items + i;
            if constexpr (use_evidence) {
                const float mass = page >= sinks && page < evidence_stop ? evidence[page] : 0.0f;
                keys[i] = isfinite(mass) && mass > 0.0f ?
                        (uint64_t(__float_as_uint(mass)) << 32) | uint32_t(page) : 0;
            } else {
                keys[i] = page < n_pages ? novelty[page] : 0;
            }
        }
        sort_t(scratch.sort).SortDescending(keys);
        __syncthreads();
    }
    if (threadIdx.x < threads*items/32) flags[threadIdx.x] = inherited ? inherited[threadIdx.x] : 0;
    __syncthreads();
    if (use_evidence || novelty) {
#pragma unroll
        for (int i = 0; i < items; ++i) {
            if (threadIdx.x*items + i < reserve && (!use_evidence || keys[i])) {
                const uint32_t page = uint32_t(keys[i]);
                atomicOr(&flags[page/32], 1u << (page%32));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int page = threadIdx.x*items + i;
        const bool pinned = reserve && (flags[page/32] & (1u << (page%32)));
        keys[i] = pinned ? (uint64_t(0xffffffffu) << 32) | uint32_t(page) : (page < n_pages ? scores[page] : 0);
    }
    __syncthreads();
    if (threadIdx.x < threads*items/32) {
        if (exported) exported[threadIdx.x] = flags[threadIdx.x];
        flags[threadIdx.x] = 0;
    }
    __syncthreads();
    sort_t(scratch.sort).SortDescending(keys);
    __syncthreads();

    int min_take = take;
    float prefix_mass[items];
    if constexpr (adaptive_heads) {
        unsigned local_best = 0;
        unsigned local_protected = 0;
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const unsigned key = unsigned(keys[i] >> 32);
            if (key == 0xffffffffu) ++local_protected;
            else local_best = max(local_best, key);
        }
        const unsigned best = reduce_t(scratch.reduce).Reduce(local_best, max_score_op{});
        if (!threadIdx.x) best_score = best;
        __syncthreads();
        const unsigned count = reduce_t(scratch.reduce).Sum(local_protected);
        if (!threadIdx.x) protected_count = count;
        __syncthreads();
        const float max_score = decode_score(best_score)*qk_scale;
        // These are upper-bound query/key scores, not exact attention mass.
        // Keep at least half the unprotected budget even for a sharp peak.
        float weights[items];
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const unsigned key = unsigned(keys[i] >> 32);
            const float score = decode_score(key)*qk_scale;
            const float delta = logit_softcap > 0.0f ?
                logit_softcap*(tanhf(score/logit_softcap) - tanhf(max_score/logit_softcap)) : score - max_score;
            weights[i] = key && key != 0xffffffffu && isfinite(delta) ? expf(fminf(delta, 0.0f)) : 0.0f;
        }
        float total;
        mass_scan_t(scratch.mass_scan).ExclusiveSum(weights, prefix_mass, total);
        if (!threadIdx.x) total_mass = total;
        __syncthreads();
        const int keep_protected = min(int(protected_count), take);
        min_take = keep_protected + (take - keep_protected + 1)/2;
    }

#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int rank = threadIdx.x*items + i;
        bool keep = rank < take;
        if constexpr (adaptive_heads) {
            keep = keep && (target_mass >= 1.0f || rank < min_take || !(total_mass > 0.0f) ||
                    prefix_mass[i] < target_mass*total_mass);
        }
        if (keep) {
            const uint32_t page = uint32_t(keys[i]);
            atomicOr(&flags[page/32], 1u << (page%32));
        }
    }
    __syncthreads();
    int selected[items];
    int offsets[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int page = threadIdx.x*items + i;
        selected[i] = (flags[page/32] >> (page%32)) & 1u;
    }
    scan_t(scratch.scan).ExclusiveSum(selected, offsets);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        if (selected[i]) {
            out[offsets[i]] = threadIdx.x*items + i;
        }
    }
}


} // namespace muse_select

static void muse_lc_select_dirty(const void * base, int first, int count, const void * primary) {
    muse_select::invalidate(base, first, count, primary);
}

static void muse_lc_select_free(const void * start, size_t size) {
    muse_select::release(start, size);
}

static void muse_lc_select_refresh() {
    if (muse_select::reuse_enabled() || muse38kn::enabled(23)) ++muse_select::selection_epoch;
}

static bool muse_lc_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int page_rows, int take, int recent, int sinks, int32_t * out,
        const float * evidence = nullptr, int evidence_pages = 0, int evidence_reserve = 0,
        int kv_group = -1, float target_mass = 1.0f, const dense_attention::step * step = nullptr,
        muse38j_paged::rerank_keys reused_keys = {}, uint64_t evidence_epoch = 0) {
    using namespace muse_select;
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    if (!q || !k || !out || !q->data || !k->data || !mapped(k) ||
            (page_rows != 64 && page_rows != 128 && page_rows != 256) || k->ne[1]%page_rows ||
            q->type != GGML_TYPE_F32 || q->ne[0] != width || q->ne[1] < 1 || q->ne[1] > muse_prefill_limit() ||
            q->ne[2] != 32 || q->ne[3] != 1 || q->nb[0] != sizeof(float) ||
            q->nb[1]%sizeof(float) || q->nb[2]%sizeof(float) ||
            k->ne[0] != width || k->ne[2] != heads || k->ne[3] != 1 ||
            (k->type != GGML_TYPE_Q4_0 && k->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    const auto * base = k->view_src;
    const size_t head_size = ggml_row_size(k->type, width);
    if (!base || base->data != k->data || base->ne[0] != features ||
            base->ne[2] != 1 || base->ne[3] != 1 || base->ne[1] < k->ne[1] ||
            base->ne[1] > 1048576 || base->ne[1]%page_rows || k->nb[2] != head_size ||
            k->nb[1] != heads*head_size || base->nb[1] != k->nb[1]) {
        return false;
    }
    const int pages = int(k->ne[1]/page_rows);
    if (pages > max_pages || take < 1 || take > pages || recent < 0 || sinks < 0 || kv_group >= heads ||
            recent + sinks > take) {
        return false;
    }
    const cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }
    const std::lock_guard<std::mutex> lock(mutex);
    auto entry = std::find_if(records.begin(), records.end(),
            [&](const record & item) { return item.base == base->data; });
    if (entry == records.end()) {
        const int capacity = std::min(max_pages, int(base->ne[1]/page_rows));
        records.push_back({base->data, ctx.device, page_rows, std::vector<uint8_t>(capacity)});
        entry = records.end() - 1;
        const size_t bytes = size_t(capacity)*features*sizeof(half2) + sizeof(unsigned)*max_pages/32;
        const cudaError_t result = cudaMalloc(&entry->bounds, bytes);
        if (result != cudaSuccess) {
            (void) cudaGetLastError();
            entry->bounds = nullptr;
            GGML_LOG_WARN("Muse sparse KV selector could not allocate %.2f MiB on CUDA%d: %s\n",
                    (double) capacity*features*sizeof(half2)/1048576.0, ctx.device, cudaGetErrorString(result));
            return false;
        }
        entry->exported = reinterpret_cast<unsigned *>(entry->bounds + size_t(capacity)*features);
        CUDA_CHECK(cudaEventCreateWithFlags(&entry->done, cudaEventDisableTiming));
    } else if (!entry->bounds || entry->device != ctx.device || entry->page_rows != page_rows) {
        return false;
    } else {
        CUDA_CHECK(cudaStreamWaitEvent(stream, entry->done, 0));
    }

    // Always-kept pages only need metadata after they become selectable.
    for (int begin = sinks; begin < pages - recent;) {
        if (entry->valid[begin]) {
            ++begin;
            continue;
        }
        int end = begin + 1;
        while (end < pages - recent && !entry->valid[end]) {
            ++end;
        }
        if (k->type == GGML_TYPE_Q8_0) {
            summarize<32><<<end-begin, features, 0, stream>>>(
                    static_cast<const muse_kv_block<32> *>(k->data), entry->bounds, begin, page_rows);
        } else {
            summarize<16><<<end-begin, features, 0, stream>>>(
                    static_cast<const muse_kv_block<16> *>(k->data), entry->bounds, begin, page_rows);
        }
        CUDA_CHECK(cudaGetLastError());
        std::fill(entry->valid.begin() + begin, entry->valid.begin() + end, 1);
        begin = end;
    }

    static const float alpha = [] {
        const char * env = std::getenv("MUSE_LC_SPARSE_ALPHA");
        const float value = env ? std::strtof(env, nullptr) : 1.0f;
        return std::isfinite(value) ? std::max(0.0f, std::min(1.0f, value)) : 1.0f;
    }();
    static const bool normalize = !std::getenv("MUSE_LC_SPARSE_RAW");
    static const int unusual = [] {
        const char * s = std::getenv("MUSE_LC_DISTINCT");
        return s ? std::clamp(std::atoi(s), 0, 4096) : 0;
    }();
    const int evidence_stop = std::min(evidence_pages, pages - recent);
    // Keep part of the budget available for the current query. The causal
    // sink/recent ranges already have guaranteed slots.
    const int protected_pages = evidence && evidence_stop > sinks ?
            std::clamp(evidence_reserve, 0, std::max(0, take - sinks - recent - 1)) : 0;
    const int reserve = protected_pages ? protected_pages : std::min(unusual, (take - sinks - recent)/2);
    static const bool share = std::getenv("MUSE_LC_SHARE") && std::atoi(std::getenv("MUSE_LC_SHARE")) == 1;
    const unsigned * inherited = nullptr;
    unsigned * exported = nullptr;
    term_priority terms{};
    auto primary = records.end();
    if (reserve && share && !protected_pages) {
        const auto write = writes.find(base->data);
        const auto key = write == writes.end() ? nullptr : write->second.primary;
        if (key == base->data) {
            entry->shared_pages = pages;
            entry->shared_recent = recent;
            entry->shared_sinks = sinks;
            entry->shared_reserve = reserve;
            exported = entry->exported;
            terms = write->second.terms;
            terms.count = std::min(terms.count, reserve);
        } else if (key) {
            primary = std::find_if(records.begin(), records.end(), [&](const record & item) {
                return item.base == key && item.device == ctx.device && item.page_rows == page_rows &&
                    item.shared_pages == pages && item.shared_recent == recent &&
                    item.shared_sinks == sinks && item.shared_reserve == reserve && item.done;
            });
            if (primary != records.end()) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, primary->done, 0));
                inherited = primary->exported;
                static const bool reported = [] {
                    GGML_LOG_INFO("Muse LC sharing first-layer distinct pages across global layers\n");
                    return true;
                }();
                GGML_UNUSED(reported);
            }
        }
    }
    ggml_cuda_pool_alloc<uint64_t> scores(ctx.pool(), pages);
    ggml_cuda_pool_alloc<uint64_t> distinct(ctx.pool());
    uint64_t * novelty = reserve && !inherited && !protected_pages ? distinct.alloc(pages) : nullptr;
    const auto * mask = dst->src[3];
    const auto * tree = dst->src[9];
    const bool decode = step && step->sparse() && q->ne[1] <= 16;
    const bool compact_tree = decode && ggml_cuda_muse_38j_has_tree_mask(dst) && tree && tree->data;
    const bool can_route = kv_group < 0 && page_rows == muse38k::page_size && normalize &&
            alpha == 1.f && k->type == GGML_TYPE_Q4_0 && !muse_lc_reference &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X &&
            (!decode || compact_tree || (!tree && mask && mask->data && mask->type == GGML_TYPE_F16 &&
                         mask->ne[0] >= k->ne[1] && mask->nb[0] == sizeof(half)));
    const auto plan = can_route ? muse38k::make_plan(muse38k::settings(), pages, take, sinks, recent, reserve, decode)
                                : muse38k::plan{};
    const int head_stride = int(q->nb[2]/sizeof(float));
    const auto * query = static_cast<const float *>(q->data);
    muse38kn_selection::cuda_state * exact = nullptr;
    const auto * v = dst->src[2];
    const int32_t * tree_desc = compact_tree ? static_cast<const int32_t *>(tree->data) : nullptr;
    if (muse38kn::enabled(23) && plan.count && decode && compact_tree && v && v->data &&
            !step->deferred && !step->focus.count && step->batch == q->ne[1] && recent > 0 &&
            evidence_epoch && protected_pages && take <= muse38kn_selection::max_selected &&
            muse_selection::worth_reusing(pages, take)) {
        if (!entry->exact_attempted) {
            entry->exact_attempted = true;
            const auto result = cudaMalloc(&entry->exact, sizeof(*entry->exact));
            if (result == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                entry->exact = nullptr;
            } else {
                CUDA_CHECK(result);
            }
        }
        exact = entry->exact;
        if (exact) {
            const muse38kn_selection::fingerprint key{step->request, selection_epoch, evidence_epoch, evidence,
                    v->data, stream, pages, sinks, recent, take, reserve, evidence_stop, int(q->ne[1])};
            const int progress = entry->exact_cycle.next(key, step->generated);
            muse38kn_selection::compare<<<1, 256, 0, stream>>>(exact, query, head_stride, progress > 0,
                    tree_desc, pages, recent, progress);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        entry->exact_cycle.reset();
    }
    const int * skip = exact ? &exact->skip : nullptr;

    // Only reuse short speculative decode rounds after the question
    // evidence has been recorded. Keep the exact full-ranking path for
    // question processing, prefill, focus changes and adaptive heads.
    muse_selection::device_state * candidates = nullptr;
    int stripe = 0;
    if (!exact && reuse_enabled() && !muse_lc_reference && step && step->sparse() && !step->focus.count &&
            step->batch > 1 && q->ne[1] >= 2 && q->ne[1] <= 16 &&
            page_rows == muse_selection::page_rows && kv_group < 0 && normalize &&
            protected_pages && muse_selection::worth_reusing(pages, take)) {
        if (!entry->allocation_attempted) {
            entry->allocation_attempted = true;
            const auto result = cudaMalloc(&entry->candidates, sizeof(*entry->candidates));
            if (result == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                entry->candidates = nullptr;
            } else {
                CUDA_CHECK(result);
            }
        }
        candidates = entry->candidates;
        if (candidates) {
            const bool allow = entry->selection.next(step->request, selection_epoch, step->generated,
                    pages, sinks, recent, take, reserve, evidence_stop);
            stripe = entry->selection.stripe;
            muse_selection::compare<<<1, 256, 0, stream>>>(candidates, query, head_stride, allow);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        entry->selection.request = 0;
    }
    ggml_cuda_pool_alloc<muse38k::channels> channels(ctx.pool());
    ggml_cuda_pool_alloc<muse38k::work> scratch(ctx.pool());
    if (plan.count) {
        auto * values = channels.alloc(pages);
        auto * state = scratch.alloc(1);
        score<false, true><<<pages, 128, 0, stream>>>(entry->bounds, query, head_stride, recent, sinks, pages,
                alpha, normalize, scores.get(), novelty, 0, candidates, stripe, values, skip);
        CUDA_CHECK(cudaGetLastError());
        muse38k::route(stream, values, plan, state, pages, query, head_stride, static_cast<const char *>(k->data),
                muse_lc_recent_view(k), decode && mask ? static_cast<const half *>(mask->data) : nullptr, scores.get(),
                tree_desc, int(q->ne[1]), skip,
                k->nb[1] == muse38j_paged::pitch && k->nb[2] == muse38j_paged::pitch/2 ?
                    reused_keys : muse38j_paged::rerank_keys{});
    } else if (kv_group >= 0) {
        score<true><<<pages, 128, 0, stream>>>(entry->bounds, static_cast<const float *>(q->data),
                int(q->nb[2]/sizeof(float)), recent, sinks, pages, alpha, false, scores.get(), novelty, kv_group);
    } else {
        score<><<<pages, 128, 0, stream>>>(entry->bounds, query, head_stride, recent, sinks, pages,
                alpha, normalize, scores.get(), novelty, 0, candidates, stripe);
    }
    CUDA_CHECK(cudaGetLastError());
    if (novelty && terms.count) {
        // Exact-token matches consume a subset of the reserved pages.
        // The total budget, physical ordering and causal masks stay intact.
        promote<<<1, 16, 0, stream>>>(novelty, terms, sinks, pages-recent);
        CUDA_CHECK(cudaGetLastError());
        static const bool noted_terms = [=] {
            GGML_LOG_INFO("Muse LC matched-token reservation active, pages=%d of %d\n", terms.count, reserve);
            return true;
        }();
        GGML_UNUSED(noted_terms);
    }
    const int minimum_ranked = candidates ? sinks + recent + (pages - recent - sinks)/8 : pages;
    if (muse38kn::enabled(24) && kv_group < 0 && !novelty && !inherited && !exported && take <= minimum_ranked &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
        const auto choose = [&](auto block_items, auto use_evidence) {
            muse38kn_selection::select_bounded<decltype(block_items)::value, decltype(use_evidence)::value><<<1, 256, 0, stream>>>(
                    scores.get(), out, pages, take, reserve, evidence, evidence_stop, sinks, exact);
        };
        const auto dispatch = [&](auto use_evidence) {
            if (pages <= 1024) choose(std::integral_constant<int, 4>{}, use_evidence);
            else if (pages <= 2048) choose(std::integral_constant<int, 8>{}, use_evidence);
            else choose(std::integral_constant<int, 16>{}, use_evidence);
        };
        if (protected_pages) dispatch(std::true_type{});
        else dispatch(std::false_type{});
    } else if (kv_group >= 0) {
        CUDA_CHECK(cudaMemsetAsync(out, -1, size_t(take)*sizeof(*out), stream));
        float qk_scale, logit_softcap;
        std::memcpy(&qk_scale, dst->op_params, sizeof(float));
        std::memcpy(&logit_softcap, dst->op_params + 2, sizeof(float));
        const auto choose = [&](auto block_items, auto use_evidence) {
            select_sorted<decltype(block_items)::value, decltype(use_evidence)::value, true><<<1, 256, 0, stream>>>(
                    scores.get(), out, pages, take, novelty, reserve, inherited, exported, evidence, evidence_stop, sinks,
                    target_mass, qk_scale, logit_softcap);
        };
        const auto dispatch = [&](auto use_evidence) {
            if (pages <= 1024) choose(std::integral_constant<int, 4>{}, use_evidence);
            else if (pages <= 2048) choose(std::integral_constant<int, 8>{}, use_evidence);
            else choose(std::integral_constant<int, 16>{}, use_evidence);
        };
        if (protected_pages) dispatch(std::true_type{});
        else dispatch(std::false_type{});
    } else if (protected_pages) {
        if (pages <= 1024) {
            select_sorted<4, true><<<1, 256, 0, stream>>>(
                    scores.get(), out, pages, take, nullptr, reserve, nullptr, nullptr, evidence, evidence_stop, sinks,
                    1.0f, 1.0f, 0.0f, exact);
        } else if (pages <= 2048) {
            select_sorted<8, true><<<1, 256, 0, stream>>>(
                    scores.get(), out, pages, take, nullptr, reserve, nullptr, nullptr, evidence, evidence_stop, sinks,
                    1.0f, 1.0f, 0.0f, exact);
        } else {
            select_sorted<16, true><<<1, 256, 0, stream>>>(
                    scores.get(), out, pages, take, nullptr, reserve, nullptr, nullptr, evidence, evidence_stop, sinks,
                    1.0f, 1.0f, 0.0f, exact);
        }
        static const bool noted_evidence = [=] {
            GGML_LOG_INFO("Muse LC question evidence active, reserving up to %d of %d pages\n",
                    protected_pages, take);
            return true;
        }();
        GGML_UNUSED(noted_evidence);
    } else if (pages <= 1024) {
        select_sorted<4><<<1, 256, 0, stream>>>(scores.get(), out, pages, take, novelty, reserve, inherited, exported);
    } else if (pages <= 2048) {
        select_sorted<8><<<1, 256, 0, stream>>>(scores.get(), out, pages, take, novelty, reserve, inherited, exported);
    } else {
        select_sorted<16><<<1, 256, 0, stream>>>(scores.get(), out, pages, take, novelty, reserve, inherited, exported);
    }
    CUDA_CHECK(cudaGetLastError());
    if (plan.count && muse38k::validation()) muse38k::verify(stream, plan, scratch.get(), out, pages, take);
    if (exact) {
        muse38kn_selection::remember<<<1, 256, 0, stream>>>(
                exact, out, query, head_stride, tree_desc, pages, take, sinks, recent);
        CUDA_CHECK(cudaGetLastError());
        if (muse38kn::validate()) {
            static thread_local bool checked[2] = {};
            if (!checked[0] || !checked[1]) {
                int reused;
                int32_t ids[muse38kn_selection::max_selected];
                CUDA_CHECK(cudaMemcpyAsync(&reused, &exact->skip, sizeof(reused), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(ids, out, take*sizeof(*out), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                GGML_ASSERT(reused == 0 || reused == 1);
                for (int i = 0; i < take; ++i) {
                    GGML_ASSERT(muse38kn_selection::valid_id(i, ids[i], i ? ids[i-1] : -1, pages, take, sinks, recent));
                }
                if (!checked[reused]) {
                    GGML_LOG_INFO("Muse 38k-next selected page list validated reuse=%d pages=%d take=%d\n",
                                  reused, pages, take);
                    checked[reused] = true;
                }
            }
        }
    }
    if (candidates) {
        muse_selection::remember<<<1, 256, 0, stream>>>(candidates, out, take, query, head_stride);
        CUDA_CHECK(cudaGetLastError());
        static const bool validate = [] {
            const auto * value = std::getenv("MUSE_38I_VALIDATE");
            return value && !std::strcmp(value, "1");
        }();
        if (validate) {
            struct diagnostics {
                bool checked[2] = {};
                int samples = 0;
                int reused_count = 0;
            };
            static thread_local diagnostics groups[3];
            auto & stats = groups[pages > 2048 ? 2 : pages > 1024 ? 1 : 0];
            if (stats.samples < 130) {
                int reused = 0;
                std::vector<int32_t> ids(take);
                CUDA_CHECK(cudaMemcpyAsync(&reused, &candidates->reuse, sizeof(reused), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(ids.data(), out, take*sizeof(*out), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                GGML_ASSERT(reused == 0 || reused == 1);
                GGML_ASSERT(ids.front() >= 0 && ids.back() < pages);
                for (int i = 0; i < take; ++i) {
                    if (i) GGML_ASSERT(ids[i] > ids[i-1]);
                    if (i < sinks) GGML_ASSERT(ids[i] == i);
                    if (i >= take - recent) GGML_ASSERT(ids[i] == pages-take+i);
                }
                if (!stats.checked[reused]) {
                    GGML_LOG_INFO("Muse 38i sparse selector validated %s, %d of %d pages\n",
                            reused ? "reuse" : "full sweep", take, pages);
                    stats.checked[reused] = true;
                }
                stats.reused_count += reused;
                if (++stats.samples == 130) {
                    GGML_LOG_INFO("Muse 38i selector reused %d/%d layer calls at %d pages\n",
                            stats.reused_count, stats.samples, pages);
                }
            }
        }
    }
    if (inherited) CUDA_CHECK(cudaEventRecord(primary->done, stream));
    CUDA_CHECK(cudaEventRecord(entry->done, stream));

    static const bool logged = [=] {
        GGML_LOG_INFO("Muse sparse KV selector active, page=%d, take=%d, recent=%d, sinks=%d, alpha=%.2f, query=0, distinct=%d\n",
                page_rows, take, recent, sinks, alpha, protected_pages ? 0 : reserve);
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}

#endif
