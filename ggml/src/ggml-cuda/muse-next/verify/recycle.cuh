#pragma once

#include "interface.h"
#include "muse-38j-recycle-wire.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif
#include <math_constants.h>
#include <cstddef>

namespace muse_recycle {
inline constexpr int threads = 128;
inline constexpr int tile_size = 4096;
inline constexpr int partitions = (muse_verify::vocabulary + tile_size - 1) / tile_size;
static_assert(partitions <= threads, "one final CTA must cover every partition");

inline constexpr std::size_t scratch_rows(int rows) {
    return std::size_t(rows) * partitions;
}

__device__ inline bool before(item a, item b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

__device__ inline void insert(top_row & row, item candidate) {
    if (row.count == top_k && !before(candidate, row.data[top_k - 1])) return;
    const int end = min(int(row.count), top_k - 1);
    int at = end;
    while (at > 0 && before(candidate, row.data[at - 1])) {
        row.data[at] = row.data[at - 1];
        --at;
    }
    row.data[at] = candidate;
    row.count = end + 1;
}

__device__ inline top_row merge(const top_row & a, const top_row & b) {
    top_row out{};
    if (a.count < 0 || b.count < 0) {
        out.count = -1;
        return out;
    }
    int i = 0, j = 0;
    while (out.count < top_k && (i < a.count || j < b.count)) {
        const bool from_a = j == b.count || (i < a.count && before(a.data[i], b.data[j]));
        out.data[out.count++] = from_a ? a.data[i++] : b.data[j++];
    }
    return out;
}

__device__ inline void reduce_block(top_row * shared, const top_row & local) {
    const int lane = threadIdx.x;
    shared[lane] = local;
    __syncthreads();
    for (int step = threads / 2; step > 0; step /= 2) {
        if (lane < step) shared[lane] = merge(shared[lane], shared[lane + step]);
        __syncthreads();
    }
}

static __global__ void partition_logits(const float * logits, std::size_t stride, top_row * partial) {
    __shared__ top_row shared[threads];
    const int tile = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int first = tile * tile_size;
    const int last = min(first + tile_size, muse_verify::vocabulary);
    top_row local{};
    for (int id = first + lane; id < last; id += threads) {
        const float value = logits[std::size_t(row) * stride + id];
        if (isfinite(value)) {
            insert(local, {id, value});
        } else if (value != -CUDART_INF_F) {
            // NaN and positive infinity do not yield meaningful logit gaps.
            local.count = -1;
            break;
        }
    }
    reduce_block(shared, local);
    if (lane == 0) partial[row * partitions + tile] = shared[0];
}

static __global__ void gather_rows(const top_row * partial, top_row * result) {
    __shared__ top_row shared[threads];
    const int row = blockIdx.x, lane = threadIdx.x;
    top_row local{};
    if (lane < partitions) local = partial[row * partitions + lane];
    reduce_block(shared, local);
    if (lane == 0) {
        const auto top = shared[0];
        result[row] = top.count < 0 ? top_row{} : top;
    }
}

inline cudaError_t launch(const float * scores, std::size_t stride, int rows, top_row * scratch,
                          top_row * result, cudaStream_t stream) {
    if (!scores || stride < muse_verify::vocabulary || rows < 1 || rows > muse_verify::max_rows ||
            !scratch || !result) {
        return cudaErrorInvalidValue;
    }
    partition_logits<<<dim3(partitions, rows), threads, 0, stream>>>(scores, stride, scratch);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    gather_rows<<<rows, threads, 0, stream>>>(scratch, result);
    return cudaPeekAtLastError();
}
}
