#pragma once
#include "interface.h"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif
#include <cstddef>

namespace muse_verify {
// Cover full vocab rows. A tie for a winning logit or a nonfinite score
// delegates the selected path to the CPU sampler.
inline constexpr int threads=128;
inline constexpr int entries_per_block=4096;
inline constexpr int partitions=(vocabulary+entries_per_block-1)/entries_per_block;
struct winner {
    float logit;
    int id;
    int ties;
    int invalid;
};
__device__ inline winner merge(winner a,winner b) {
    const int invalid=a.invalid|b.invalid;
    winner out=a;
    if (a.id<0 || (b.id>=0 && b.logit>a.logit)) out=b;
    else if (b.id>=0 && a.logit==b.logit) {
        out.ties=1;
        if (b.id<a.id) out.id=b.id;
    }
    out.invalid=invalid;
    return out;
}
__device__ inline winner warp_winner(winner best) {
    for (int offset=16; offset; offset/=2) {
        winner candidate{
            __shfl_down_sync(0xffffffff,best.logit,offset),
            __shfl_down_sync(0xffffffff,best.id,offset),
            __shfl_down_sync(0xffffffff,best.ties,offset),
            __shfl_down_sync(0xffffffff,best.invalid,offset),
        };
        if ((threadIdx.x & 31)+offset < 32) best=merge(best,candidate);
    }
    return best;
}

template<bool compact>
static __global__ void reduce_logits(const float * scores,std::size_t stride,winner * partial) {
    __shared__ winner local[threads];
    const int tile=blockIdx.x, row=blockIdx.y, lane=threadIdx.x;
    winner best{0.f,-1,0,0};
    const int start=tile*entries_per_block;
    const int limit=min(vocabulary,start+entries_per_block);
    for (int id=start+lane; id<limit; id+=threads) {
        const float score=scores[std::size_t(row)*stride+id];
        if (isfinite(score)) best=merge(best,{score,id,0,0});
        else best.invalid=1;
    }
    if constexpr (compact) {
        best=warp_winner(best);
        if ((lane & 31)==0) local[lane/32]=best;
        __syncthreads();
        if (lane<32) {
            winner part{0.f,-1,0,0};
            if (lane<threads/32) part=local[lane];
            part=warp_winner(part);
            if (lane==0) partial[row*partitions+tile]=part;
        }
        return;
    }
    local[lane]=best;
    __syncthreads();
    for (int step=threads/2; step; step/=2) {
        if (lane<step) local[lane]=merge(local[lane],local[lane+step]);
        __syncthreads();
    }
    if (!lane) partial[row*partitions+tile]=local[0];
}
static __global__ void walk_tree(tree plan,const winner * partial,answer_path * dst) {
    if (threadIdx.x!=0) return;
    answer_path out{};
    int row=0;
    while (row>=0 && out.size<max_path) {
        winner best{0.f,-1,0,0};
        for (int j=0; j<partitions; ++j) best=merge(best,partial[row*partitions+j]);
        if (best.id<0 || best.invalid || best.ties) {
            out.size=0;
            break;
        }
        out.row[out.size]=row;
        if (plan.compact) {
            out.input[out.size]=plan.token[row];
            out.next_token=best.id;
        }
        out.token[out.size++]=best.id;
        int next=-1;
        for (int j=row+1; j<plan.size; ++j) {
            if (plan.parent[j]==row && plan.token[j]==best.id) {
                next=j;
                break;
            }
        }
        row=next;
    }
    out.deferred=plan.compact;
    *dst=out;
}
inline cudaError_t launch(const float * scores,std::size_t stride,const tree & plan,
                          winner * scratch,answer_path * dst,cudaStream_t stream) {
    if (!scores || stride<vocabulary || !valid_tree(plan) || !scratch || !dst)
        return cudaErrorInvalidValue;
    if (plan.compact) {
        reduce_logits<true><<<dim3(partitions,plan.size),threads,0,stream>>>(scores,stride,scratch);
    } else {
        reduce_logits<false><<<dim3(partitions,plan.size),threads,0,stream>>>(scores,stride,scratch);
    }
    auto status=cudaPeekAtLastError();
    if (status!=cudaSuccess) return status;
    walk_tree<<<1,32,0,stream>>>(plan,scratch,dst);
    return cudaPeekAtLastError();
}
}
