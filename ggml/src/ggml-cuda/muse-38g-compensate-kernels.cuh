#pragma once

#include "common.cuh"
#include <cub/block/block_scan.cuh>
#include <math_constants.h>

namespace muse_compensate {

constexpr int page_rows = 256;
constexpr int strata = 256;
constexpr int max_context = 1048576;
constexpr int samples = 8;
constexpr int dim = 128;
constexpr int threads = 256;

using eligible_scan = cub::BlockScan<int, threads>;

struct stratum {
    int row[samples];
    int count;
};

static __device__ bool has_page(const int * selected, int count, int page) {
    int begin = 0;
    while (begin < count) {
        const int mid = begin + (count - begin)/2;
        if (selected[mid] == page) return true;
        if (selected[mid] >= 0 && selected[mid] < page) begin = mid + 1;
        else count = mid;
    }
    return false;
}

// Scan only the shared causal support of the verifier queries. A row with
// a mask bias, a branch-specific dependency, or a sequence gap stays out.
static __global__ void plan_strata(const half * mask, int mask_stride, int queries, int num_pages,
        const int * selected, int num_selected, stratum * plan) {
    const int lane = threadIdx.x;
    selected += size_t(blockIdx.y)*num_selected;
    const int pages_per_stratum = (num_pages + strata - 1)/strata;
    const int first = blockIdx.x*pages_per_stratum;
    constexpr int max_pages_per_stratum = max_context/(strata*page_rows);
    __shared__ bool omitted[max_pages_per_stratum];
    __shared__ eligible_scan::TempStorage scan;
    if (lane < pages_per_stratum) {
        const int p = first + lane;
        omitted[lane] = p < num_pages && !has_page(selected, num_selected, p);
    }
    __syncthreads();

    unsigned eligible = 0;
    for (int i = 0; i < pages_per_stratum; ++i) {
        if (!omitted[i]) continue;
        const int physical = (first + i)*page_rows + lane;
        bool visible = true;
        for (int q = 0; q < queries && visible; ++q) {
            visible = __half2float(mask[size_t(q)*mask_stride + physical]) == 0.0f;
        }
        eligible |= unsigned(visible) << i;
    }

    const int local_count = __popc(eligible);
    int before, count;
    eligible_scan(scan).ExclusiveSum(local_count, before, count);
    stratum & out = plan[blockIdx.y*strata + blockIdx.x];
    if (lane == 0) out.count = count;
    const int sample_count = min(count, samples);
    for (int j = 0; j < sample_count; ++j) {
        const int sample = ((2*j + 1)*count)/(2*sample_count);
        if (sample < before || sample >= before + local_count) continue;
        unsigned e = eligible;
        for (int k = before; k < sample; ++k) e &= e - 1;
        out.row[j] = (first + __ffs(e) - 1)*page_rows + lane;
    }
}

static __global__ void summarize_q4(const block_q4_0 * k, const block_q4_0 * v, int source_stride,
        block_q4_0 * packed_k, block_q4_0 * packed_v, int packed_stride, int heads,
        int packed_rows, const stratum * plan, half * mask, int mask_stride, int queries,
        int mask_queries, float fraction) {
    const auto & bucket = plan[blockIdx.z*strata + blockIdx.x];
    const int count = min(bucket.count, samples);
    const int channel = threadIdx.x;
    const int lane = channel % QK4_0;
    const int block = channel / QK4_0;
    if (channel >= heads*dim) return;

    const auto * src = (blockIdx.y ? v : k) + size_t(blockIdx.z)*heads*dim/QK4_0;
    auto * dst = (blockIdx.y ? packed_v : packed_k) + size_t(blockIdx.z)*packed_rows*packed_stride;
    float mean = 0.0f;
    for (int i = 0; i < count; ++i) {
        const auto & values = src[size_t(bucket.row[i])*source_stride + block];
        const int packed = values.qs[lane % 16];
        const int q = ((lane < 16 ? packed : packed >> 4) & 15) - 8;
        mean = fmaf(float(q), __half2float(values.d), mean);
    }
    if (count) mean /= count;

    float largest = fabsf(mean);
    for (int offset = 16; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    const half stored_scale = __float2half_rn(largest/7.0f);
    const float scale = __half2float(stored_scale);
    const int q = scale > 0.0f && isfinite(mean) ? min(15, max(0, __float2int_rn(mean/scale) + 8)) : 8;
    const int other = __shfl_xor_sync(0xffffffffu, q, 16);
    auto & out = dst[size_t(blockIdx.x)*packed_stride + block];
    if (lane == 0) out.d = stored_scale;
    if (lane < 16) out.qs[lane] = uint8_t(q | (other << 4));

    if (blockIdx.y == 0 && channel < mask_queries) {
        mask[(size_t(blockIdx.z)*mask_queries + channel)*mask_stride + blockIdx.x] = __float2half_rn(
            bucket.count && channel < queries ? logf(fraction*bucket.count) : -CUDART_INF_F);
    }
}

} // namespace muse_compensate
