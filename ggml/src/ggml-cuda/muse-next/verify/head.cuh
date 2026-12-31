#pragma once

#include "kernel.cuh"
#include "recycle.cuh"

namespace muse_verify {
inline constexpr int head_tile_vocab = 16;
inline constexpr int head_tiles = vocabulary / head_tile_vocab;
inline constexpr int head_tiles_per_partition = entries_per_block / head_tile_vocab;
inline constexpr int head_max_cols = 16;
static_assert(vocabulary % head_tile_vocab == 0 && entries_per_block % head_tile_vocab == 0);

struct head_transform {
    float scale;
    float bias;
    float inverse_cap = 0.f;
    float cap = 0.f;

    __device__ __forceinline__ float apply(float value) const {
        const auto scaled = __fmaf_rn(scale, value, bias);
        return cap > 0.f ? __fmul_rn(tanhf(__fmul_rn(scaled, inverse_cap)), cap) : scaled;
    }
};

// MMA's four-lane groups own two query columns and two token IDs per lane.
// Store final logits for CPU fallback and reduce the scores before they spill to global memory.
template<int Panels>
struct head_epilogue {
    static_assert(Panels == 1 || Panels == 2);
    head_transform transform;
    winner * partial;
    int tile;
    int cols;
    winner local[Panels * 2]{};

    __device__ __forceinline__ head_epilogue(head_transform tr, winner * output, int tile_index, int n)
        : transform(tr), partial(output), tile(tile_index), cols(n) {
        #pragma unroll
        for (int i = 0; i < Panels * 2; ++i) local[i].id = -1;
    }

    __device__ __forceinline__ void operator()(float * dst, int col, int m, int row, float value) {
        const float score = transform.apply(value);
        dst[size_t(col)*m + row] = score;
        auto & best = local[(col / 8) * 2 + (col % 2)];
        if (isfinite(score)) best = merge(best, {score, row, 0, 0});
        else best.invalid = 1;
    }

    __device__ __forceinline__ void finish() {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int i = 0; i < Panels * 2; ++i) {
            auto best = local[i];
            #pragma unroll
            for (int step = 16; step >= 4; step /= 2) {
                const winner other{
                    __shfl_down_sync(0xffffffff, best.logit, step),
                    __shfl_down_sync(0xffffffff, best.id, step),
                    __shfl_down_sync(0xffffffff, best.ties, step),
                    __shfl_down_sync(0xffffffff, best.invalid, step),
                };
                if (lane + step < 32) best = merge(best, other);
            }
            const int col = (i / 2) * 8 + 2*(lane & 3) + i % 2;
            if (lane < 4 && col < cols) partial[tile*cols + col] = best;
        }
    }
};

static __global__ void merge_head_tiles(const winner * tiles, int cols, winner * partial) {
    __shared__ winner shared[threads / 32];
    const int part = blockIdx.x, col = blockIdx.y;
    const int lane = threadIdx.x;
    const int first = part*head_tiles_per_partition;
    const int last = min(head_tiles, first + head_tiles_per_partition);
    winner best{0.f, -1, 0, 0};
    for (int t = first + lane; t < last; t += threads) best = merge(best, tiles[t*cols + col]);
    best = warp_winner(best);
    if ((lane & 31) == 0) shared[lane / 32] = best;
    __syncthreads();
    if (lane < 32) {
        best = lane < threads / 32 ? shared[lane] : winner{0.f, -1, 0, 0};
        best = warp_winner(best);
        if (lane == 0) partial[col*partitions + part] = best;
    }
}


// A tile with a maximum below the four partition leaders cannot contribute
// any recycled tokens. Inspect invalid tiles to distinguish -Inf from NaN/+Inf.
static __global__ void recycle_head_tiles(const float * scores, size_t stride, const winner * tiles,
        int cols, muse_recycle::top_row * result) {
    namespace rec = muse_recycle;
    __shared__ rec::top_row shared[rec::threads];
    const int part = blockIdx.x, col = blockIdx.y, lane = threadIdx.x;
    const int first = part * head_tiles_per_partition;
    const int last = min(head_tiles, first + head_tiles_per_partition);
    rec::top_row local{};
    for (int t = first + lane; t < last; t += rec::threads) {
        const auto best = tiles[t*cols + col];
        if (best.id >= 0) rec::insert(local, {best.id, best.logit});
    }
    rec::reduce_block(shared, local);
    const bool has_cut = shared[0].count == rec::top_k;
    const auto cut = shared[0].data[rec::top_k - 1];
    __syncthreads();

    local = {};
    for (int t = first + lane; t < last; t += rec::threads) {
        const auto best = tiles[t*cols + col];
        if (!best.invalid && has_cut && rec::before(cut, {best.id, best.logit})) continue;
        const auto * row = scores + size_t(col)*stride;
        #pragma unroll
        for (int j = 0; j < head_tile_vocab; ++j) {
            const int id = t*head_tile_vocab + j;
            const float score = row[id];
            if (isfinite(score)) rec::insert(local, {id, score});
            else if (score != -CUDART_INF_F) local.count = -1;
            if (local.count < 0) break;
        }
        if (local.count < 0) break;
    }
    rec::reduce_block(shared, local);
    if (lane == 0) result[col*partitions + part] = shared[0];
}

inline cudaError_t recycle_head(const float * scores, size_t stride, const winner * tiles, int rows,
        muse_recycle::top_row * scratch, muse_recycle::top_row * result, cudaStream_t stream) {
    static_assert(partitions == muse_recycle::partitions && entries_per_block == muse_recycle::tile_size);
    if (!scores || stride < vocabulary || !tiles || rows < 1 || rows > head_max_cols || !scratch || !result) {
        return cudaErrorInvalidValue;
    }
    recycle_head_tiles<<<dim3(partitions, rows), muse_recycle::threads, 0, stream>>>(
        scores, stride, tiles, rows, scratch);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    muse_recycle::gather_rows<<<rows, muse_recycle::threads, 0, stream>>>(scratch, result);
    return cudaPeekAtLastError();
}

} // namespace muse_verify
