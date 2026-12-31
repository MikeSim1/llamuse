#pragma once

#include "muse-38k-policy.h"
#include "../muse-38kn.h"
#include "muse-38kn-top-k.cuh"
#include "muse-38j-paged-kernel.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>

namespace muse38k {

struct channels {
    unsigned upper[2];
    unsigned middle[2];
};

struct work {
    lanes ranks;
    shortlist input, output;
    uint64_t hits[capacity];
};

static __device__ unsigned sortable(float score) {
    return isfinite(score) ? ordered(__float_as_uint(score)) : 0u;
}

static __device__ float unpack(uint64_t key) {
    const unsigned rank = unsigned(key >> 32);
    return __uint_as_float(rank ^ (rank & 0x80000000u ? 0x80000000u : 0xffffffffu));
}

template<int items, bool bounded>
static __global__ void nominate(const channels * values, plan p, work * state, const int * skip = nullptr) {
    if (skip && *skip) return;
    using sort = cub::BlockRadixSort<uint64_t, 256, items>;
    uint64_t keys[items];
    const int c = int(blockIdx.x);
    const int thread = int(threadIdx.x);
    const bool middle = p.dual && c >= (p.groups ? 2 : 1);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int page = thread*items + i;
        unsigned rank = 0;
        if (page >= p.first && page < p.stop) {
            const auto & entry = values[page];
            const auto * src = middle ? entry.middle : entry.upper;
            rank = p.groups ? src[c & 1] : max(src[0], src[1]);
        }
        keys[i] = rank ? packed(rank, page) : 0;
    }
    if constexpr (bounded) {
        __shared__ muse38kn_top_k::scratch select;
        __shared__ uint64_t top[capacity];
        __shared__ int count;
        if (thread < capacity) top[thread] = 0;
        if (!thread) count = 0;
        const auto floor = muse38kn_top_k::threshold(keys, p.count, select);
        for (int i = 0; i < items; ++i) {
            if (keys[i] && keys[i] >= floor) {
                const int idx = atomicAdd(&count, 1);
                if (idx < p.count) top[idx] = keys[i];
            }
        }
        __syncthreads();
        if (thread < capacity) {
            const auto ranked = muse38kn_top_k::warp_sort_descending(top[thread]);
            if (thread < p.count) state->ranks.top[c][thread] = ranked;
        }
    } else {
        __shared__ typename sort::TempStorage temp;
        sort(temp).SortDescendingBlockedToStriped(keys);
        if (thread < p.count) state->ranks.top[c][thread] = keys[0];
    }
}

static __global__ void merge(plan p, work * state, const int * skip = nullptr) {
    if (threadIdx.x) return;
    if (skip && *skip) {
        state->input.count = state->output.count = 0;
        return;
    }
    int favored = -1;
    if (p.groups) {
        float contrast[2] = {};
        for (int c = 0; c < p.channels; ++c) {
            const auto * keys = state->ranks.top[c];
            if (keys[p.count-1]) contrast[c & 1] += unpack(keys[0]) - unpack(keys[p.count-1]);
        }
        favored = preference(contrast[0], contrast[1]);
    }
    combine(p, state->ranks, favored, state->input);
}

// One block per candidate, two KV groups, sixteen 16-row tiles per page.
// Read the anchor query only. Each warp loads its Q4 key tile once and
// evaluates all sixteen query heads in that group on the tensor cores.
template<bool capture = false>
static __global__ void refine(work * state, const float * query, int stride, const char * keys,
        muse_lc_recent_range hot, const half * mask, const int32_t * tree, int nq, const int * skip = nullptr,
        muse38j_paged::rerank_keys reuse = {}) {
#if defined(TURING_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    using namespace ggml_cuda_mma;
    using namespace muse38j_paged;
    using A = tile<16, 8, half2>;
    using C = tile<16, 16, float>;
    constexpr int warps = 8;
    const int item = int(blockIdx.x);
    if ((skip && *skip) || item >= state->input.count) return;
    const int physical_page = state->input.ids[item];
    const int page_start = physical_page*page_size;
    char * captured = nullptr;
    if constexpr (capture) {
        // Resident keys are already local. Keep only cold pages, and publish
        // each only for this attention operation.
        if (item < reuse.capacity && !hot_page(hot, page_start)) {
            captured = reuse.data + size_t(item)*page_size*pitch;
        }
    }
    // ggml's MMA helpers address lanes by threadIdx.x.
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    __shared__ __align__(16) half2 qtile[32*row_stride];
    __shared__ __align__(16) half2 ktile[warps*tile_rows*row_stride];
    __shared__ uint64_t winners[warps];
    for (int h = warp; h < 32; h += warps) {
        const auto * q = query + h*stride;
        for (int i = lane; i < width/2; i += 32) {
            qtile[h*row_stride + i] = __floats2half2_rn(q[i*2], q[i*2+1]);
        }
    }
    __syncthreads();
    auto * local = ktile + warp*tile_rows*row_stride;
    uint64_t best = 0;
#pragma unroll 1
    for (int block = warp; block < 2*page_size/tile_rows; block += warps) {
        const int group = block & 1;
        const int at = (block >> 1)*tile_rows;
#pragma unroll
        for (int i = lane; i < tile_rows*width/8; i += 32) {
            const int row = i/(width/8);
            const int col = (i%(width/8))*8;
            const auto * src = muse_lc_recent_row(hot, keys, page_start + at + row, pitch);
            const auto * k = reinterpret_cast<const block_q4_0 *>(src + group*pitch/2);
            auto * tile = reinterpret_cast<half *>(local + row*row_stride) + (col/QK4_0)*QK4_0 + (col%QK4_0)/2;
            if (captured) {
                auto * copy = reinterpret_cast<block_q4_0 *>(captured + size_t(at + row)*pitch + group*pitch/2);
                unpack4<true>(k, tile, col, copy);
            } else {
                unpack4(k, tile, col);
            }
        }
        __syncwarp();
        C dot;
#pragma unroll
        for (int i = 0; i < width/tile_rows; ++i) {
            A qa, kb;
            load_ldmatrix(qa, qtile + group*heads_per_kv*row_stride + i*tile_rows/2, row_stride);
            load_ldmatrix(kb, local + i*tile_rows/2, row_stride);
            mma(dot, qa, kb);
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < C::ne; ++j) {
            const int row = at + C::get_j(j);
            const float bias = tree ? (muse38j::tree_mask_bits(tree, nq, page_start + row, 0) ? -CUDART_INF_F : 0.f) :
                mask ? __half2float(mask[page_start + row]) : 0.f;
            const unsigned rank = sortable(dot.x[j]);
            if (rank && isfinite(bias)) {
                // A flat page must not manufacture a crossing at row 255.
                const unsigned interior = row > 0 && row < page_size-4 ? 1u << 23 : 0;
                const uint64_t value = packed(rank, interior | (unsigned(item) << 8) | row);
                if (value > best) best = value;
            }
        }
    }
    for (int d = 16; d; d >>= 1) {
        const uint64_t value = __shfl_down_sync(0xffffffffu, best, d);
        if (value > best) best = value;
    }
    if (!lane) winners[warp] = best;
    __syncthreads();
    if (!lane && !warp) {
        for (int i = 1; i < warps; ++i) if (winners[i] > best) best = winners[i];
        state->hits[item] = best & ~(uint64_t(1) << 23);
        if (captured) reuse.slots[physical_page] = item;
    }
#else
    GGML_UNUSED_VARS(state, query, stride, keys, hot, mask, tree, nq, skip, reuse);
    NO_DEVICE_CODE;
#endif
}

static __global__ void inject(plan p, work * state, uint64_t * scores, const int * skip = nullptr) {
    if (skip && *skip) return;
    const int lane = int(threadIdx.x);
    uint64_t value = (p.rerank || p.span) && lane < state->input.count ? state->hits[lane] : 0;
    if (p.rerank) {
        // A single warp sorts finite maxima. Break equal scores by
        // nomination order rather than by the address of the winning row.
        if (value) value |= uint64_t(255-lane) << 24;
        for (int width = 2; width <= capacity; width <<= 1) {
            for (int d = width >> 1; d; d >>= 1) {
                const uint64_t other = __shfl_xor_sync(0xffffffffu, value, d);
                const bool want_max = ((lane & width) == 0) == ((lane & d) == 0);
                if (want_max ? other > value : other < value) value = other;
            }
        }
        state->hits[lane] = value;
    }
    __syncwarp();
    if (!lane) {
        choose(p, state->input, state->hits, state->output);
        for (int i = 0; i < state->output.count; ++i) {
            const int id = state->output.ids[i];
            scores[id] = packed(priority, unsigned(id));
        }
    }
}

static void route(cudaStream_t stream, const channels * values, plan p, work * state, int pages,
        const float * q, int stride, const char * k, muse_lc_recent_range hot, const half * mask, uint64_t * scores,
        const int32_t * tree = nullptr, int nq = 0, const int * skip = nullptr,
        muse38j_paged::rerank_keys reused_keys = {}) {
    if (muse38kn::enabled(24)) {
        if (pages <= 1024) nominate<4, true><<<p.channels, 256, 0, stream>>>(values, p, state, skip);
        else if (pages <= 2048) nominate<8, true><<<p.channels, 256, 0, stream>>>(values, p, state, skip);
        else nominate<16, true><<<p.channels, 256, 0, stream>>>(values, p, state, skip);
    } else {
        if (pages <= 1024) nominate<4, false><<<p.channels, 256, 0, stream>>>(values, p, state, skip);
        else if (pages <= 2048) nominate<8, false><<<p.channels, 256, 0, stream>>>(values, p, state, skip);
        else nominate<16, false><<<p.channels, 256, 0, stream>>>(values, p, state, skip);
    }
    CUDA_CHECK(cudaGetLastError());
    merge<<<1, 1, 0, stream>>>(p, state, skip);
    CUDA_CHECK(cudaGetLastError());
    if (p.rerank || p.span) {
        if (reused_keys.data) {
            refine<true><<<p.count, dim3(32, 8), 0, stream>>>(state, q, stride, k, hot, mask, tree, nq, skip, reused_keys);
        } else {
            refine<<<p.count, dim3(32, 8), 0, stream>>>(state, q, stride, k, hot, mask, tree, nq, skip);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    inject<<<1, capacity, 0, stream>>>(p, state, scores, skip);
    CUDA_CHECK(cudaGetLastError());
}

static void verify(cudaStream_t stream, plan p, work * state, const int * selected, int pages, int take) {
    static thread_local int samples[2] = {};
    int & count = samples[int(p.span || p.rerank)];
    if (count >= 26) return;
    ++count;
    work copy{};
    std::vector<int> ids(take);
    CUDA_CHECK(cudaMemcpyAsync(&copy, state, sizeof(copy), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ids.data(), selected, size_t(take)*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    GGML_ASSERT(copy.input.count >= 0 && copy.input.count <= p.count);
    GGML_ASSERT(copy.output.count >= 0 && copy.output.count <= p.promote);
    for (int i = 0; i < take; ++i) {
        GGML_ASSERT(ids[i] >= 0 && ids[i] < pages && (!i || ids[i-1] < ids[i]));
        if (i < p.first) GGML_ASSERT(ids[i] == i);
        if (i >= take-(pages-p.stop)) GGML_ASSERT(ids[i] == pages-take+i);
    }
    for (int i = 0; i < copy.input.count; ++i) {
        const int id = copy.input.ids[i];
        GGML_ASSERT(id >= p.first && id < p.stop);
        for (int j = 0; j < i; ++j) GGML_ASSERT(copy.input.ids[j] != id);
        if (p.rerank && i > 0) GGML_ASSERT(copy.hits[i-1] >= copy.hits[i]);
    }
    for (int i = 0; i < copy.output.count; ++i) {
        const int id = copy.output.ids[i];
        GGML_ASSERT(id >= p.first && id < p.stop && std::binary_search(ids.begin(), ids.end(), id));
    }
    GGML_LOG_INFO("Muse 38k routing verified channels=%d shortlist=%d promoted=%d rerank=%d span=%d pages=%d\n",
            p.channels, copy.input.count, copy.output.count, int(p.rerank), int(p.span), pages);
}
} // namespace muse38k
