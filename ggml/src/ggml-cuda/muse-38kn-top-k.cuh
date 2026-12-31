#pragma once

#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

namespace muse38kn_top_k {

constexpr int threads = 256;
constexpr int buckets = 256;

struct range {
    uint64_t lo;
    uint64_t hi;
};

struct unite {
    __device__ range operator()(range a, range b) const {
        return {a.lo < b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi};
    }
};

struct scratch {
    union {
        cub::BlockReduce<range, threads>::TempStorage reduce;
        cub::BlockScan<int, threads>::TempStorage scan;
    } temp;
    int histogram[buckets];
    int shift;
    int kth;
    int done;
    uint64_t prefix;
    uint64_t mask;
};

// All threads in the block participate. Higher scores rank first. Zero can
// stand for both padding and an absent candidate, so a zero result allows
// the caller to handle a short list according to its existing rules.
template<int items>
static __device__ uint64_t threshold(const uint64_t (&keys)[items], int kth, scratch & s) {
    const int thread = int(threadIdx.x);
    if (!thread) {
        s.prefix = 0;
        s.mask = 0;
        s.kth = kth;
    }
    __syncthreads();
    for (;;) {
        const uint64_t prefix = s.prefix, mask = s.mask;
        range local{UINT64_MAX, 0};
#pragma unroll
        for (int i = 0; i < items; ++i) {
            if ((keys[i] & mask) == prefix) local = unite{}(local, {keys[i], keys[i]});
        }
        const range all = cub::BlockReduce<range, threads>(s.temp.reduce).Reduce(local, unite{});
        s.histogram[thread] = 0;
        if (!thread) {
            s.done = all.hi == all.lo;
            if (s.done) {
                s.prefix = all.hi;
            } else {
                const int top_bit = 63 - __clzll(all.lo ^ all.hi);
                s.shift = top_bit > 7 ? top_bit - 7 : 0;
            }
        }
        __syncthreads();
        if (s.done) {
            const uint64_t result = s.prefix;
            __syncthreads();
            return result;
        }
        const int shift = s.shift;
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const bool include = (keys[i] & mask) == prefix;
            const int digit = int((keys[i] >> shift) & 255u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const unsigned lanes = __ballot_sync(0xffffffffu, include);
            if (include) {
                const unsigned peers = __match_any_sync(lanes, digit);
                if ((thread & 31) == __ffs(peers) - 1) atomicAdd(&s.histogram[digit], __popc(peers));
            }
#else
            if (include) atomicAdd(&s.histogram[digit], 1);
#endif
        }
        __syncthreads();
        const int digit = buckets - 1 - thread;
        const int count = s.histogram[digit];
        int greater = 0;
        cub::BlockScan<int, threads>(s.temp.scan).ExclusiveSum(count, greater);
        const int rank = s.kth;
        __syncthreads();
        if (greater < rank && rank <= greater + count) {
            s.kth = rank - greater;
            s.prefix = prefix | (uint64_t(digit) << shift);
            s.mask = mask | (uint64_t(255) << shift);
        }
        __syncthreads();
    }
}

static __device__ uint64_t warp_sort_descending(uint64_t key) {
    const int lane = int(threadIdx.x) & 31;
#pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
        for (int d = width / 2; d; d /= 2) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, key, d);
            const bool take_max = ((lane & width) == 0) == ((lane & d) == 0);
            if (take_max ? other > key : other < key) key = other;
        }
    }
    return key;
}

} // namespace muse38kn_top_k
