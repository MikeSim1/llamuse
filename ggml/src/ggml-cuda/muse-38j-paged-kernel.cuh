#pragma once

#include "../muse-38j-mask.h"
#include "mma.cuh"
#include "muse-38g-page-policy.h"
#include "muse-38j-split-math.h"
#include "muse-recent.cuh"

#include <math_constants.h>

namespace muse38j_paged {

constexpr int page = 256;
constexpr int width = 128;
constexpr int kv_heads = 2;
constexpr int heads_per_kv = 16;
constexpr int queries_per_block = 8;
constexpr int tile_rows = 16;
constexpr int row_stride = (width + 8)/2;
constexpr int pitch = kv_heads*width/QK4_0*sizeof(block_q4_0);

struct bank_view {
    const char * data = nullptr;
    int rows = 0;
    const int * index = nullptr;
};

struct rerank_keys {
    char * data = nullptr;
    int * slots = nullptr;
    int capacity = 0;
};

struct page_item {
    int physical;
    int fixed;
    muse_lc_pages::page_move move;
};

struct partition_pages {
    page_item * items = nullptr;
    int * counts = nullptr;
};

struct source {
    const char * k;
    const char * v;
    const int * ids;
    muse_lc_recent_range hot_k;
    muse_lc_recent_range hot_v;
    bank_view fixed;
    const muse_lc_pages::page_move * moves = nullptr;
    bank_view historical = {};
    rerank_keys reranked = {};
    partition_pages partitions = {};
    int peer_begin = 0;
    int peer_end = 0;
    int base_row = 0;
    bool peer_only = false;
};

struct input {
    const char * q;
    size_t query_stride;
    size_t head_stride;
    const half * dense_mask;
    int mask_stride;
    const int32_t * tree_mask;
    int queries;
    float scale;
    int row_base = 0;
    const int32_t * limits = nullptr;
};

static __device__ bool hot_page(muse_lc_recent_range range, int row) {
    return (range.data && row >= range.first && row + page <= range.end) ||
           (range.prefix && row + page <= range.prefix_end);
}

static __device__ const char * bank_page(bank_view bank, int slot, bool values) {
    return bank.data + (size_t(values)*bank.rows + slot*page)*pitch;
}

static __device__ page_item selected_page(const source & src, int selected) {
    const int physical = src.ids[selected];
    return {physical, src.fixed.data ? src.fixed.index[physical] : -1,
        src.moves ? src.moves[selected] : muse_lc_pages::page_move{-1, -1}};
}

static __device__ bool resident_page(const source & src, const page_item & item, bool fused) {
    const int row = item.physical*page;
    // An in-flight fused fill still reads the original allocation.
    return item.move.hit >= 0 || (!fused && item.move.fill >= 0) || item.fixed >= 0 ||
        (hot_page(src.hot_k, row) && hot_page(src.hot_v, row));
}

static __device__ const char * reranked_page(rerank_keys view, int physical) {
    if (!view.data) return nullptr;
    const int slot = view.slots[physical];
    return slot >= 0 && slot < view.capacity ? view.data + size_t(slot)*page*pitch : nullptr;
}

// Keep each page in its original softmax slot and preserve the order within
// that slot. A single planner supplies both partitions and all head blocks.
static __global__ void prepare_partitions(source src, int pages, int slots, bool fused) {
    const int slot = int(threadIdx.x);
    if (slot >= slots) return;
    const int first = slot*pages/slots;
    const int end = (slot + 1)*pages/slots;
    int resident = 0, mapped = 0;
    for (int i = first; i < end; ++i) {
        const auto item = selected_page(src, i);
        if (resident_page(src, item, fused)) {
            src.partitions.items[first + resident++] = item;
        } else {
            src.partitions.items[pages + first + mapped++] = item;
        }
    }
    src.partitions.counts[slot] = resident;
    src.partitions.counts[slots + slot] = mapped;
}

// The existing cache planner publishes fill tags before its callback returns.
// Populate only those slots. A cache hit needs no copy or token reordering.
template<bool reuse = false>
static __global__ void fill_bank(source src) {
    const int selected = int(blockIdx.x);
    const auto move = src.moves[selected];
    if (move.fill < 0) return;
    const int physical = src.ids[selected], row = physical*page;
    const bool values = blockIdx.y != 0;
    const int fixed = src.fixed.data ? src.fixed.index[physical] : -1;
    const char * from = fixed >= 0 ? bank_page(src.fixed, fixed, values) : nullptr;
    if constexpr (reuse) {
        if (!from && !values) from = reranked_page(src.reranked, physical);
    }
    if (!from) {
        from = muse_lc_recent_row(values ? src.hot_v : src.hot_k, values ? src.v : src.k, row, pitch);
    }
    auto * to = const_cast<char *>(bank_page(src.historical, move.fill, values));
    for (int word = int(threadIdx.x); word < page*pitch/int(sizeof(uint4)); word += int(blockDim.x)) {
        reinterpret_cast<uint4 *>(to)[word] = reinterpret_cast<const uint4 *>(from)[word];
    }
}

template<bool cache = false>
static __device__ void unpack4(const block_q4_0 * blocks, half * out, int element, block_q4_0 * captured = nullptr) {
    const auto & block = blocks[element/QK4_0];
    const int offset = (element%QK4_0)/2;
    uint32_t values;
    ggml_cuda_memcpy_1<4, 2>(&values, block.qs + offset);
    const half d = block.d;
    if constexpr (cache) {
        auto & target = captured[element/QK4_0];
        ggml_cuda_memcpy_1<4, 2>(target.qs + offset, &values);
        if (offset == 0) target.d = d;
    }
    const float scale = __half2float(d);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int nibbles = (values >> (8*c)) & 0xff;
        out[c] = __float2half_rn(scale*((nibbles & 0xf) - 8));
        out[c + QK4_0/2] = __float2half_rn(scale*((nibbles >> 4) - 8));
    }
}

// 38k optionally reads one tile for the entire 8/16-query verification batch.
// One partition owns each selected page, including both lanes of a cold fill.
// Each warp owns one query, so its physical-row mask is shared by all heads.
template<bool linear = false, int batch = queries_per_block, bool fuse = false, bool next = false, bool peer = false>
static __global__ __launch_bounds__(32*batch, (fuse ? 1 : 2))
void attention(source src, input in, int pages, muse38j_split::partition part, float * states) {
#if defined(TURING_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    using namespace ggml_cuda_mma;
    using A = tile<16, 8, half2>;
    using C = tile<16, 16, float>;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp*32 + lane;
    static_assert(batch == 8 || (batch == 16 && fuse));
    static_assert(!linear || (!fuse && !next));
    const int query = int(blockIdx.y)*batch + warp;
    const int kv_head = int(blockIdx.z);
    const int head_begin = kv_head*heads_per_kv;
    const int begin = int(blockIdx.x)*pages/int(gridDim.x);
    int end = (int(blockIdx.x) + 1)*pages/int(gridDim.x);
    float * state = states + ((size_t(blockIdx.x)*in.queries + query)*kv_heads*heads_per_kv +
                              head_begin)*(width + 2);
    const page_item * planned = nullptr;
    if constexpr (next) {
        if (src.partitions.items && part != muse38j_split::partition::all) {
            const int side = part == muse38j_split::partition::mapped;
            end = begin + src.partitions.counts[side*gridDim.x + blockIdx.x];
            planned = src.partitions.items + side*pages;
            if (begin == end) {
                // A zero denominator tells merge to skip the numerator.
                if (lane < heads_per_kv) {
                    float * row = state + lane*(width + 2);
                    row[0] = -CUDART_INF_F;
                    row[1] = 0.0f;
                }
                return;
            }
        }
    }
    const char * q = in.q + query*in.query_stride + head_begin*in.head_stride;

    // Keep queries in shared memory and the FP32 output in warp registers.
    __shared__ __align__(16) half2 query8[batch == 8 ? 8*heads_per_kv*row_stride : 1];
    extern __shared__ __align__(16) half2 query16[];
    half2 * tq = batch == 8 ? query8 : query16;
    constexpr int words = pitch/kv_heads/sizeof(uint2);
    static_assert(words*sizeof(uint2)*kv_heads == pitch);
    [[maybe_unused]] __shared__ __align__(16) uint2 raw[fuse ? 2*tile_rows*words : 1];
    __shared__ __align__(16) half2 tk[tile_rows*row_stride];
    __shared__ __align__(16) half2 tv[tile_rows*row_stride];
    __shared__ float biases[batch*tile_rows];
    half2 * warp_q = tq + warp*heads_per_kv*row_stride;
    const half2 scale = __half2half2(__float2half_rn(in.scale));
    for (int h = 0; h < heads_per_kv; ++h) {
        const auto * row = reinterpret_cast<const float2 *>(q + h*in.head_stride);
#pragma unroll
        for (int c = lane; c < width/2; c += 32) {
            const float2 pair = row[c];
            warp_q[h*row_stride + c] = __hmul2(scale, __floats2half2_rn(pair.x, pair.y));
        }
    }
    C output[width/tile_rows] = {};
    float max0 = -CUDART_INF_F, max1 = -CUDART_INF_F;
    float sum0 = 0.0f, sum1 = 0.0f;
    if constexpr (linear) {
        if (in.row_base) {
            const float * row0 = state + C::get_i(0)*(width + 2);
            const float * row1 = state + C::get_i(2)*(width + 2);
            max0 = row0[0]; sum0 = row0[1];
            max1 = row1[0]; sum1 = row1[1];
#pragma unroll
            for (int i = 0; i < width/tile_rows; ++i) {
#pragma unroll
                for (int j = 0; j < C::ne; ++j) {
                    output[i].x[j] = state[C::get_i(j)*(width + 2) + 2 + i*tile_rows + C::get_j(j)];
                }
            }
            __syncwarp();
        }
    }
    for (int selected = begin; selected < end; ++selected) {
        const page_item item = linear ? page_item{selected, -1, {-1, -1}} :
            planned ? planned[selected] : selected_page(src, selected);
        const int base_row = item.physical*page;
        if constexpr (peer) {
            const bool secondary = base_row >= src.peer_begin && base_row < src.peer_end;
            if (secondary != src.peer_only) continue;
        }
        const auto move = item.move;
        const int fixed = item.fixed;
        if (!linear && !planned && part != muse38j_split::partition::all) {
            const bool resident = resident_page(src, item, fuse);
            if ((part == muse38j_split::partition::resident) != resident) continue;
        }
        const int cached = move.hit >= 0 ? move.hit : move.fill;
        const char * reranked = nullptr;
        if constexpr (next) {
            if (move.hit < 0 && fixed < 0) reranked = reranked_page(src.reranked, item.physical);
        }
        for (int at = 0; at < page; at += tile_rows) {
            if constexpr (fuse) {
                if (move.fill >= 0) {
                    // Each KV head writes a disjoint half-row. Consume the same
                    // staged tile in shared memory instead of rereading global RAM.
                    for (int i = tid; i < 2*tile_rows*words; i += batch*32) {
                        const bool value = i >= tile_rows*words;
                        const int r = (i/words)%tile_rows + at;
                        const int offset = kv_head*pitch/kv_heads + (i%words)*sizeof(uint2);
                        const char * from = fixed >= 0 ? bank_page(src.fixed,fixed,value) + size_t(r)*pitch :
                            !value && reranked ? reranked + size_t(r)*pitch :
                            muse_lc_recent_row(value ? src.hot_v : src.hot_k, value ? src.v : src.k, base_row+r, pitch);
                        auto * to = const_cast<char *>(bank_page(src.historical,move.fill,value)) + size_t(r)*pitch;
                        const auto pair = *reinterpret_cast<const uint2 *>(from + offset);
                        *reinterpret_cast<uint2 *>(to + offset) = pair;
                        raw[i] = pair;
                    }
                    __syncthreads();
                }
            }
            if (tid < tile_rows*width/8) {
                // Each thread loads four packed bytes and expands both nibbles.
                const int row = tid/(width/8);
                const int col = (tid%(width/8))*8;
                const int physical = base_row + at + row;
                const size_t offset = size_t(at + row)*pitch;
                const char * k;
                const char * v;
                if (fuse && move.fill >= 0) {
                    k = reinterpret_cast<const char *>(raw + row*words);
                    v = reinterpret_cast<const char *>(raw + (tile_rows+row)*words);
                } else {
                    k = linear ? src.k + size_t(physical)*pitch : cached >= 0 ? bank_page(src.historical, cached, false) + offset :
                        fixed >= 0 ? bank_page(src.fixed, fixed, false) + offset : reranked ? reranked + offset :
                        muse_lc_recent_row(src.hot_k, src.k, physical-src.base_row, pitch);
                    v = linear ? src.v + size_t(physical)*pitch : cached >= 0 ? bank_page(src.historical, cached, true) + offset :
                        fixed >= 0 ? bank_page(src.fixed, fixed, true) + offset :
                        muse_lc_recent_row(src.hot_v, src.v, physical-src.base_row, pitch);
                    k += kv_head*pitch/kv_heads;
                    v += kv_head*pitch/kv_heads;
                }
                const int col_half = (col/QK4_0)*QK4_0 + (col%QK4_0)/2;
                unpack4(reinterpret_cast<const block_q4_0 *>(k), reinterpret_cast<half *>(tk + row*row_stride) + col_half, col);
                unpack4(reinterpret_cast<const block_q4_0 *>(v), reinterpret_cast<half *>(tv + row*row_stride) + col_half, col);
            }
            if (lane < tile_rows) {
                const int p = (linear ? in.row_base : 0) + base_row + at + lane;
                biases[warp*tile_rows + lane] = in.tree_mask ?
                    (muse38j::tree_mask_bits(in.tree_mask, in.queries, p, query) ? -CUDART_INF_F : 0.0f) :
                    (linear && in.limits) ? (p <= in.limits[query] ? 0.0f : -CUDART_INF_F) :
                    __half2float(in.dense_mask[size_t(query)*in.mask_stride + p]);
            }
            __syncthreads();

            C score;
#pragma unroll
            for (int i = 0; i < width/tile_rows; ++i) {
                A query_tile, keys;
                load_ldmatrix(query_tile, warp_q + i*tile_rows/2, row_stride);
                load_ldmatrix(keys, tk + i*tile_rows/2, row_stride);
                mma(score, query_tile, keys);
            }
            float tile_max0 = -CUDART_INF_F, tile_max1 = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < C::ne; ++j) {
                score.x[j] += biases[warp*tile_rows + C::get_j(j)];
                if ((j/2)%2 == 0) tile_max0 = fmaxf(tile_max0, score.x[j]);
                else              tile_max1 = fmaxf(tile_max1, score.x[j]);
            }
            tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 1));
            tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 2));
            tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 1));
            tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 2));
            const float next0 = fmaxf(max0, tile_max0);
            const float next1 = fmaxf(max1, tile_max1);
            const float rescale0 = sum0 > 0.0f ? __expf(max0 - next0) : 0.0f;
            const float rescale1 = sum1 > 0.0f ? __expf(max1 - next1) : 0.0f;
            float tile_sum0 = 0.0f, tile_sum1 = 0.0f;
            A weights;
#pragma unroll
            for (int j = 0; j < A::ne; ++j) {
                const float next_max = j%2 == 0 ? next0 : next1;
                const float w0 = next_max == -CUDART_INF_F ? 0.0f : __expf(score.x[2*j] - next_max);
                const float w1 = next_max == -CUDART_INF_F ? 0.0f : __expf(score.x[2*j + 1] - next_max);
                weights.x[j] = __floats2half2_rn(w0, w1);
                if (j%2 == 0) tile_sum0 += w0 + w1;
                else          tile_sum1 += w0 + w1;
            }
            tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 1);
            tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 2);
            tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 1);
            tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 2);
            sum0 = rescale0*sum0 + tile_sum0;
            sum1 = rescale1*sum1 + tile_sum1;
            max0 = next0;
            max1 = next1;
#pragma unroll
            for (int i = 0; i < width/tile_rows; ++i) {
                A values;
                load_ldmatrix_trans(values, tv + i*tile_rows/2, row_stride);
#pragma unroll
                for (int j = 0; j < C::ne; ++j) {
                    output[i].x[j] *= (j/2)%2 == 0 ? rescale0 : rescale1;
                }
                mma(output[i], weights, values);
            }
            __syncthreads();
        }
    }

    if (lane%4 == 0) {
        float * row0 = state + C::get_i(0)*(width + 2);
        float * row1 = state + C::get_i(2)*(width + 2);
        row0[0] = max0;
        row0[1] = sum0;
        row1[0] = max1;
        row1[1] = sum1;
    }
#pragma unroll
    for (int i = 0; i < width/tile_rows; ++i) {
#pragma unroll
        for (int j = 0; j < C::ne; ++j) {
            state[C::get_i(j)*(width + 2) + 2 + i*tile_rows + C::get_j(j)] = output[i].x[j];
        }
    }
#else
    GGML_UNUSED_VARS(src, in, pages, part, states);
    NO_DEVICE_CODE;
#endif
}

} // namespace muse38j_paged
