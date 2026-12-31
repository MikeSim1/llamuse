#pragma once
#include "pp-dp.cuh"
namespace muse_hook {
template<bool Two> void run_idp(ggml_backend_cuda_context &ctx,const ggml_tensor*w,const ggml_tensor*x,ggml_tensor*y,const ggml_tensor *up=nullptr){
    const int N=(int)x->ne[1],M=(int)w->ne[1],K=(int)w->ne[0];
    GGML_ASSERT(K%256==0 && M%16==0 && (Two?w->type==GGML_TYPE_IQ2_S:w->type==GGML_TYPE_IQ3_S));
    GGML_ASSERT(x->ne[0]==K && y->ne[0]==M && y->type==GGML_TYPE_F32 && y->nb[0]==4);
    GGML_ASSERT(x->ne[2]==1 && x->ne[3]==1 && x->nb[0]==ggml_element_size(x));
    const int stride=((N+7)/8)*8;
    auto stream=ctx.stream();
    ggml_cuda_pool_alloc<int> px(ctx.pool(),stride*(K/4));
    ggml_cuda_pool_alloc<float> ds(ctx.pool(),stride*(K/32));
    static const int wa=getenv("MUSE_DPW") ? atoi(getenv("MUSE_DPW")) : 0;
    static const int exact=getenv("MUSE_IQ_DP8") ? atoi(getenv("MUSE_IQ_DP8")) : 0;
    if (N==8 && !Two && M<16384 && wa==0) {
        if (up) {
            muse_gpu::prepi<float,true,true><<<dim3(8,K/256),64,0,stream>>>(
                (const float*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/4,(const float*)up->data);
        } else if(x->type==GGML_TYPE_F32){
            muse_gpu::prepi<float,true><<<dim3(8,K/256),64,0,stream>>>((const float*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/4);
        } else if(x->type==GGML_TYPE_BF16){
            muse_gpu::prepi<__nv_bfloat16,true><<<dim3(8,K/256),64,0,stream>>>((const __nv_bfloat16*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/2);
        } else GGML_ABORT("Unsupported Muse activation");
        if (exact&2) muse_iq::iq3_vec8<4,true><<<M/16,128,0,stream>>>((const uint32_t*)w->data,px.get(),ds.get(),(float*)y->data,K,N,stride,int(y->nb[1]/4));
        else muse_iq::iq3_vec8<4><<<M/16,128,0,stream>>>((const uint32_t*)w->data,px.get(),ds.get(),(float*)y->data,K,N,stride,int(y->nb[1]/4));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if(x->type==GGML_TYPE_F32){
        muse_gpu::prepi<<<dim3(stride,K/256),64,0,stream>>>((const float*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/4);
    } else if(x->type==GGML_TYPE_BF16){
        muse_gpu::prepi<<<dim3(stride,K/256),64,0,stream>>>((const __nv_bfloat16*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/2);
    } else GGML_ABORT("Unsupported IQ activation");
    #define IQDP(W,B) muse_iq::iqdp<W,B,Two><<<dim3(M/16,(N+B-1)/B),32*W,0,stream>>>((const uint32_t*)w->data,px.get(),ds.get(),(float*)y->data,K,N,stride,int(y->nb[1]/4))
    int warps=wa ? wa : (M>=16384?2:4);
    if(Two && N==8 && warps==2 && (exact&1)){
        muse_iq::iqdp<2,8,true,true><<<M/16,64,0,stream>>>((const uint32_t*)w->data,px.get(),ds.get(),(float*)y->data,K,N,stride,int(y->nb[1]/4));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if(N>=25 && M%64==0) {
        muse_iq::iqpp<64,64,4,8,Two><<<dim3(M/64,(N+63)/64),128,0,stream>>>(
            (const uint32_t*)w->data,px.get(),ds.get(),(float*)y->data,K,N,stride,int(y->nb[1]/4));
    } else if(N<=4){ IQDP(4,4); }
    else if(N<=6){ IQDP(4,6); }
    else if(warps==1){ IQDP(1,8); }
    else if(warps==2){ IQDP(2,8); }
    else if(warps==8){ IQDP(8,8); }
    else { IQDP(4,8); }
    #undef IQDP
    CUDA_CHECK(cudaGetLastError());
}
}
