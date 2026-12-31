#pragma once
#include "muse-compact.h"

namespace muse_compact {
struct storage {
    float peak[n_rows][buckets];
    row rows[n_rows];
    float full[n_rows][n_vocab];
};

// Partition each row into disjoint buckets. The worst bucket maximum is
// a lower bound on the 64th largest score. Reject every non-finite row.
static __global__ void maxes(const float * __restrict__ logits, storage * __restrict__ s) {
    const int r=blockIdx.y, t=threadIdx.x, b=blockIdx.x;
    __shared__ float tile[8];
    float best=-CUDART_INF_F;
    int bad=0;
    for(int j=b*256+t;j<n_vocab;j+=buckets*256) {
        const float x=logits[r*n_vocab+j];
        bad |= !isfinite(x);
        best=fmaxf(best,x);
        s->full[r][j]=x;
    }
    #pragma unroll
    for(int j=16;j;j>>=1) best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,j));
    if(!(t&31)) tile[t/32]=best;
    bad=__syncthreads_or(bad);
    if(t<32) {
        best=tile[t&7];
        #pragma unroll
        for(int j=4;j;j>>=1) best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,j));
        if(t==0) {
            s->peak[r][b]=bad ? -CUDART_INF_F : best;
            if(!b) s->rows[r].count=0;
        }
    }
}
static __global__ void keep(storage * s) {
    const int t=threadIdx.x, r=blockIdx.y;
    const int lane=t&31;
    float cut=fminf(s->peak[r][lane],s->peak[r][lane+32]);
    #pragma unroll
    for(int j=16;j;j>>=1) cut=fminf(cut,__shfl_xor_sync(0xffffffff,cut,j));
    if(!isfinite(cut)) return;
    for(int j=blockIdx.x*blockDim.x+t;j<n_vocab;j+=gridDim.x*blockDim.x) {
        const float x=s->full[r][j];
        if(x>=cut) {
            const int i=atomicAdd(&s->rows[r].count,1);
            if(i<capacity) s->rows[r].data[i]={j,x};
        }
    }
}

// Rare fallback, e.g. ties, stateful token forcing or an explicit raw-logit
// consumer. The snapshot lives until the next decode on the same context.
static void restore(state & c,float * out,int which) {
    int dev=0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if(dev) CUDA_CHECK(cudaSetDevice(0));
    auto * s=static_cast<storage *>(c.scratch);
    for(int r=0;r<n_rows;++r) {
        if((which<0 || r==which) && !(c.raw & (1<<r))) {
            CUDA_CHECK(cudaMemcpy(out+n_vocab*r,s->full[r],n_vocab*sizeof(float),cudaMemcpyDeviceToHost));
            c.raw|=1<<r;
        }
    }
    if(dev) CUDA_CHECK(cudaSetDevice(dev));
}
static void release(state & c) {
    int dev=0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if(dev) CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(c.scratch));
    CUDA_CHECK(cudaFreeHost(const_cast<row *>(c.host)));
    if(dev) CUDA_CHECK(cudaSetDevice(dev));
    c={};
}
static bool submit(state & c,ggml_backend_t backend,const ggml_tensor * y) {
    auto & ctx=*static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_backend_buffer_t buf=y->view_src ? y->view_src->buffer : y->buffer;
    if(c.failed || ctx.device!=0 || !buf || buf->buft!=ggml_backend_cuda_buffer_type(0) ||
       y->type!=GGML_TYPE_F32 || y->ne[0]!=n_vocab || y->ne[1]!=n_rows ||
       ggml_nelements(y)!=n_vocab*n_rows || !ggml_is_contiguous(y)) return false;
    ggml_cuda_set_device(0);
    if(!c.scratch) {
        row * host=nullptr;
        cudaError_t err=cudaMalloc(&c.scratch,sizeof(storage));
        if(err==cudaSuccess) err=cudaMallocHost(&host,n_rows*sizeof(row));
        if(err!=cudaSuccess) {
            if(err!=cudaErrorMemoryAllocation) CUDA_CHECK(err);
            cudaGetLastError();
            if(c.scratch) CUDA_CHECK(cudaFree(c.scratch));
            GGML_LOG_INFO("Muse compact output needs %zu device bytes, using exact full logits after allocation failure\n",sizeof(storage));
            c={};c.failed=true;
            return false;
        }
        c.host=host;c.restore=restore;c.destroy=release;
        CUDA_CHECK(cudaMemsetAsync(c.scratch,0,sizeof(storage),ctx.stream()));
        GGML_LOG_INFO("Muse exact compact output enabled (%zu bytes for eight rows)\n",n_rows*sizeof(row));
    }
    auto * s=static_cast<storage *>(c.scratch);
    maxes<<<dim3(buckets,n_rows),256,0,ctx.stream()>>>(static_cast<const float *>(y->data),s);
    keep<<<dim3(128,n_rows),256,0,ctx.stream()>>>(s);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<row *>(c.host),s->rows,sizeof(s->rows),cudaMemcpyDeviceToHost,ctx.stream()));
    c.live=true;
    c.raw=0;
    return true;
}
}
