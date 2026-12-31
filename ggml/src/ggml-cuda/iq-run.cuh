#include "../muse-fastpp.h"
#include "../muse-38kn.h"
#pragma once
#include "qk-gpu.cuh"
#include "muse-iq2.cuh"
#include "muse-38f.cuh"
#include "muse-38kn-iq3-dispatch.cuh"
#include "muse-38f-dispatch.cuh"
#include "muse-38f-q4.cuh"
#include "muse-38f-prefill-iq2.cuh"
#include "muse-38f-prefill-q4.cuh"
namespace muse_hook {
template<bool Aff,bool XX=false,bool Two=false,bool Uniform=false> void run_iq(ggml_backend_cuda_context &ctx,const ggml_tensor*w,const ggml_tensor*x,ggml_tensor*y,const ggml_tensor *up=nullptr,bool sigmoid=false){
    const int N=(int)x->ne[1],M=(int)w->ne[1],K=(int)w->ne[0];
    GGML_ASSERT(ctx.device==0 && ggml_cuda_info().devices[ctx.device].cc>=800);
    GGML_ASSERT(K%256==0 && M%16==0 && (Two ? w->type==GGML_TYPE_IQ2_S : Aff ? w->type==GGML_TYPE_Q4_K : XX ? w->type==GGML_TYPE_IQ3_XXS : w->type==GGML_TYPE_IQ3_S));
    GGML_ASSERT(x->ne[0]==K && y->ne[0]==M && y->type==GGML_TYPE_F32 && y->nb[0]==4);
    GGML_ASSERT(x->ne[2]==1 && x->ne[3]==1 && x->nb[0]==ggml_element_size(x));
    static const int fast = getenv("MUSE_IQ2_ACCEL") ? atoi(getenv("MUSE_IQ2_ACCEL")) : 0;
    // The low two bits control the paired FFN kernels. The remaining bits
    // select IQ3_XXS, IQ2_S and IQ3_S for matrix products with one token.
    static const int single = getenv("MUSE_SINGLE") ? atoi(getenv("MUSE_SINGLE")) : 0;
    static const int pair_mode = getenv("MUSE_PAIR") ? atoi(getenv("MUSE_PAIR")) : 0;
    // The upload marker has already selected the corresponding packed weight layout.
    [[maybe_unused]] const bool gsq = !Uniform && muse_38f::enabled() && ctx.device == 0 &&
        ggml_cuda_info().devices[0].cc == GGML_CUDA_CC_AMPERE_GA10X &&
        muse_38f::allowed(w->type) && muse_38f::target(w);
    const auto aligned = [](const ggml_tensor * tensor, size_t boundary) {
        return tensor->data && uintptr_t(tensor->data) % boundary == 0;
    };
    const bool wide_ok = gsq && (!sigmoid || (muse38kn::enabled(7) && up)) &&
        muse38kn::prefill::projection_width(N) &&
        muse_38f::supported_shape(K, M) && x->type == GGML_TYPE_F32 &&
        y->ne[1] == N && ggml_is_matrix(y) && ggml_is_contiguous(x) &&
        ggml_is_contiguous(y) && aligned(w, 16) && aligned(x, 16) && aligned(y, 4) &&
        (!up || (up->type == GGML_TYPE_F32 && ggml_are_same_shape(x, up) &&
                 ggml_is_contiguous(up) && aligned(up, 16)));
    const bool rotate = !Aff && !Two && wide_ok && muse38kn::enabled(33);
    const bool wide_mma = wide_ok && muse38kn::enabled(8);
    // Only the final partial tile reads padding. The last store checks the actual N.
    const bool pairs = !Uniform && (wide_mma || rotate || (Two && N>16) ||
            ((pair_mode & (Aff ? 8 : XX ? 2 : 1)) && (N%64==0 || ((pair_mode & 16) && N>32))));
    const int stride=pairs ? ((N+63)/64)*64 : (N<=8?8:N<=16?16:((N+31)/32)*32);
    auto stream=ctx.stream();
    ggml_cuda_pool_alloc<uint32_t> px(ctx.pool(),(size_t)(stride/8)*(K/256)*576);
    if constexpr (Aff && !Uniform) {
        static const bool warp_override = std::getenv("MUSE_KW") != nullptr;
        if (gsq && !warp_override && N >= 2 && N <= 16 && (M == 4096 || K == 4096) &&
            x->type == GGML_TYPE_F32 && x->nb[1] >= size_t(K)*4 && x->nb[1]%16 == 0 &&
            !(uintptr_t(x->data) & 15u) && y->nb[1] >= size_t(M)*4 && y->nb[1]%4 == 0 &&
            (!up || (sigmoid && up->type == GGML_TYPE_F32 && up->nb[1] == x->nb[1] &&
                     !(uintptr_t(up->data) & 15u)))) {
            muse_38f::pack_q4((const float *)x->data, up ? (const float *)up->data : nullptr,
                              px.get(), K, N, int(x->nb[1]/4), sigmoid, stream);
            CUDA_CHECK(cudaGetLastError());
            muse_38f::project_q4((const uint32_t *)w->data, px.get(), (float *)y->data,
                                 K, M, N, int(y->nb[1]/4), stream);
            CUDA_CHECK(cudaGetLastError());
            muse_38f::audit(w, N, "packed-q4");
            return;
        }
    }
    if constexpr (!Aff) {
        if (gsq && muse_38f::verify_shape(K, M, N) && x->type == GGML_TYPE_F32 &&
            x->nb[1] >= size_t(K)*4 && x->nb[1]%4 == 0 && y->nb[1] >= size_t(M)*4 && y->nb[1]%4 == 0 &&
            (!up || (up->nb[1] == x->nb[1] && x->nb[1]%16 == 0 &&
                     !((uintptr_t(x->data) | uintptr_t(up->data)) & 15u)))) {
            constexpr int kind = Two ? 5 : XX ? 7 : 3;
            muse_38f::pack((const float *)x->data, up ? (const float *)up->data : nullptr,
                           px.get(), nullptr, K, N, int(x->nb[1]/4), XX, sigmoid, stream);
            CUDA_CHECK(cudaGetLastError());
            const auto * weights = static_cast<const uint32_t *>(w->data);
            const bool async_xx = XX && muse38kn::iq3::enabled_for(ctx, weights);
            if (async_xx) {
                if (N <= 8) {
                    muse38kn::iq3::launch<1>(weights, px.get(), (float *)y->data,
                                            K, M, N, int(y->nb[1]/4), stream);
                } else {
                    muse38kn::iq3::launch<2>(weights, px.get(), (float *)y->data,
                                            K, M, N, int(y->nb[1]/4), stream);
                }
                muse38kn::iq3::report();
            } else {
                muse_38f::project(kind, weights, px.get(), (float *)y->data,
                                  K, M, N, int(y->nb[1]/4), stream);
            }
            CUDA_CHECK(cudaGetLastError());
            muse_38f::audit(w, N, async_xx ? "streamed-iq3-xxs" : "packed-iq");
            static const bool once = [] {
                GGML_LOG_INFO("Muse 38f packed verification active (kind %d)\n", Two ? 5 : XX ? 7 : 3);
                return true;
            }();
            (void)once;
            return;
        }
    }
    {
        if (pairs) {
            static const bool interleave_on = getenv("MUSE_PP_INTERLEAVE") != nullptr;
            if constexpr (!Aff && !Two) {
                if (rotate) {
                    const auto * input = static_cast<const float *>(x->data);
                    const dim3 axes(N, K / 256);
                    if (sigmoid) {
                        muse_iq::act64<float, XX, false, true, true, true><<<axes, 64, 0, stream>>>(
                            input, px.get(), K, N, K, static_cast<const float *>(up->data));
                    } else if (up) {
                        muse_iq::act64<float, XX, false, true, true><<<axes, 64, 0, stream>>>(
                            input, px.get(), K, N, K, static_cast<const float *>(up->data));
                    } else {
                        muse_iq::act64<float, XX, false, false, true><<<axes, 64, 0, stream>>>(
                            input, px.get(), K, N, K);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    constexpr int tile = muse38kn::prefill::tokens_128_tile;
                    muse_38f::prefill_iq3_wide<XX, true><<<dim3(N/tile, M/16), tile, 0, stream>>>(
                        static_cast<const uint32_t *>(w->data), px.get(), static_cast<float *>(y->data), K, N, M);
                    CUDA_CHECK(cudaGetLastError());
                    muse_38f::audit(w, N, "38kn-rotated-iq3-prefill");
                    static const bool reported = [] {
                        GGML_LOG_INFO("Muse 38k-next rotated INT8 IQ3 prefill active\n");
                        return true;
                    }();
                    (void) reported;
                    return;
                }
            }
            if (sigmoid && up) {
                muse_iq::act64<float,XX,Aff,true,false,true><<<dim3(stride,K/256),64,0,stream>>>(
                    static_cast<const float *>(x->data), px.get(), K, N, int(x->nb[1]/4),
                    static_cast<const float *>(up->data));
            } else if(up){
                muse_iq::act64<float,XX,Aff,true><<<dim3(stride,K/256),64,0,stream>>>((const float*)x->data,px.get(),K,N,(int)x->nb[1]/4,(const float*)up->data);
            } else if(x->type==GGML_TYPE_F32){
                muse_iq::act64<float,XX,Aff><<<dim3(stride,K/256),64,0,stream>>>((const float*)x->data,px.get(),K,N,(int)x->nb[1]/4);
            } else if(x->type==GGML_TYPE_BF16){
                muse_iq::act64<__nv_bfloat16,XX,Aff><<<dim3(stride,K/256),64,0,stream>>>((const __nv_bfloat16*)x->data,px.get(),K,N,(int)x->nb[1]/2);
            } else GGML_ABORT("Unsupported IQ activation");
            if (wide_mma) {
                CUDA_CHECK(cudaGetLastError());
                [[maybe_unused]] constexpr int tile = muse38kn::prefill::tokens_128_tile;
                const auto * weights = static_cast<const uint32_t *>(w->data);
                auto * output = static_cast<float *>(y->data);
                if constexpr (Two) {
                    muse_38f::prefill_iq2_wide<<<dim3(N/tile, M/16), tile, 0, stream>>>(
                        weights, px.get(), output, K, N, M);
                } else if constexpr (Aff) {
                    muse_38f::prefill_q4(weights, px.get(), output, K, M, N, M, stream);
                } else {
                    muse_38f::prefill_iq3_wide<XX, false><<<dim3(N/tile, M/16), tile, 0, stream>>>(
                        weights, px.get(), output, K, N, M);
                }
                CUDA_CHECK(cudaGetLastError());
                muse_38f::audit(w, N, "38kn-wide-mma-prefill");
                static const bool reported = [] {
                    GGML_LOG_INFO("Muse 38k-next wide packed Tensor Core prefill active\n");
                    return true;
                }();
                (void) reported;
                return;
            }
            if constexpr (Two || Aff) {
                if (gsq && muse_38f::prefill_shape(K, M, N)) {
                    CUDA_CHECK(cudaGetLastError());
                    if constexpr (Two) {
                        muse_38f::prefill_iq2<<<dim3(N/64, M/16), muse_38f::prefill_iq2_threads, 0, stream>>>(
                            (const uint32_t *)w->data, px.get(), (float *)y->data, K, N, int(y->nb[1]/4));
                    } else {
                        muse_38f::prefill_q4((const uint32_t *)w->data, px.get(), (float *)y->data,
                                             K, M, N, int(y->nb[1]/4), stream);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    muse_38f::audit(w, N, Two ? "prefill-iq" : "prefill-q4");
                    return;
                }
            } else {
                if (gsq && muse_38f::prefill_shape(K, M, N) && ((!XX && M >= 6656) || (pair_mode & 4))) {
                    CUDA_CHECK(cudaGetLastError());
                    muse_38f::prefill<XX><<<dim3(N/64, M/16), muse_38f::prefill_threads, 0, stream>>>(
                            (const uint32_t *)w->data, px.get(), (float *)y->data, K, N, int(y->nb[1]/4));
                    CUDA_CHECK(cudaGetLastError());
                    muse_38f::audit(w, N, "prefill-iq");
                    static const bool once = [] {
                        GGML_LOG_INFO("Muse 38f shared IQ3 prefill active (kind %d)\n", XX ? 7 : 3);
                        return true;
                    }();
                    (void)once;
                    return;
                }
            }
            // Keep two panels together for narrow K. Each panel owns 8
            // activation groups per K block. Only the final panel has padding.
            const bool wide = stride > 128 && stride <= 256 && (muse_fastpp_enabled() || muse_gsq_fastpp());
            const int step = wide && interleave_on && K <= 8192 && !Two ? 128 : stride;
            const int os = int(y->nb[1]/4);
            for (int t0 = 0; t0 < N; t0 += step) {
                const int cs = std::min(step, stride - t0);
                const int cn = std::min(cs, N - t0);
                const bool interleave = interleave_on && (wide ? cs == 128 : stride > 64);
                const dim3 pair_grid = interleave ? dim3(cs/64,M/16) : dim3(M/16,cs/64);
                const uint32_t * packed = px.get() + size_t(t0/64)*(K/256)*8*576;
                float * out = (float *)y->data + size_t(t0)*os;
                #define PAIRCALL(W,BND) muse_iq::iqpair<W,BND,XX><<<pair_grid,32*W,0,stream>>>((const uint32_t*)w->data,packed,out,K,cn,os,interleave)
                if constexpr (Two) {
                    if (fast&4) muse_iq::iq2mma<1,8,12,true><<<pair_grid,32,0,stream>>>((const uint32_t*)w->data,packed,out,K,cn,os,interleave);
                    else muse_iq::iq2mma<1,8,12><<<pair_grid,32,0,stream>>>((const uint32_t*)w->data,packed,out,K,cn,os,interleave);
                } else if constexpr (Aff) {
                    muse_iq::qpair<1,8,14><<<pair_grid,32,0,stream>>>((const uint32_t*)w->data,packed,out,K,cn,os,interleave);
                } else if ((!XX && M>=6656) || (pair_mode & 4)) {
                    if constexpr (XX) {
                        PAIRCALL(1,12);
                    } else if (M >= 16384) {
                        PAIRCALL(1,12);
                    } else {
                        PAIRCALL(1,13);
                    }
                } else {
                    PAIRCALL(2,7);
                }
                #undef PAIRCALL
                CUDA_CHECK(cudaGetLastError());
            }
            return;
        }
    }
    if (sigmoid) {
        GGML_ASSERT(up && x->type==GGML_TYPE_F32 && N>0 && N<=8 && K==4096);
        muse_iq::act<float,Aff,XX,true,true><<<dim3(stride,K/256),64,0,stream>>>((const float*)x->data,px.get(),K,N,(int)x->nb[1]/4,(const float*)up->data);
    } else if (up) {
        GGML_ASSERT(x->type==GGML_TYPE_F32 && (N==8 || N==16 || (fused_38d_enabled() && N>=2 && N<=16)));
        muse_iq::act<float,Aff,XX,true><<<dim3(stride,K/256),64,0,stream>>>((const float*)x->data,px.get(),K,N,(int)x->nb[1]/4,(const float*)up->data);
    } else if(x->type==GGML_TYPE_F32){
        muse_iq::act<float,Aff,XX><<<dim3(stride,K/256),64,0,stream>>>((const float*)x->data,px.get(),K,N,(int)x->nb[1]/4);
    } else if(x->type==GGML_TYPE_BF16){
        muse_iq::act<__nv_bfloat16,Aff,XX><<<dim3(stride,K/256),64,0,stream>>>((const __nv_bfloat16*)x->data,px.get(),K,N,(int)x->nb[1]/2);
    } else GGML_ABORT("Unsupported IQ activation");
    if constexpr (Uniform) {
        static_assert(Aff && !XX && !Two);
        #define QAT_ARGS ((const uint32_t*)w->data,px.get(),(float*)y->data,K,N,int(y->nb[1]/4))
        if (N<=8) {
            if (M>=16384) muse_iq::qk4<2,1,true><<<M/16,64,0,stream>>>QAT_ARGS;
            else muse_iq::qk4<4,1,true><<<M/16,128,0,stream>>>QAT_ARGS;
        } else {
            dim3 grid(M/16,(N+15)/16);
            if (M>=16384) muse_iq::qk4<2,2,true><<<grid,64,0,stream>>>QAT_ARGS;
            else muse_iq::qk4<4,2,true><<<grid,128,0,stream>>>QAT_ARGS;
        }
        #undef QAT_ARGS
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if constexpr(Two) {
        // Two and four warps split the 26 K blocks across SM86. For the
        // 16-position graph a second panel uses the same decoded codes.
        #define IQ2DATA ((const uint32_t*)w->data,px.get(),(float*)y->data,K,N,int(y->nb[1]/4))
        // The same per-warp K partition, arithmetic and final reduction,
        // with a register budget tuned for the 3060's resident blocks.
        if ((fast&16) && N>0 && N<=8 && K==6656 && (M==19968 || M==4096)) {
            if (M==19968) muse_iq::iq2mma<2,1,14,true><<<M/16,64,0,stream>>>IQ2DATA;
            else if (N==1 && (single&8)) muse_iq::iq2mma<4,1,6,true,true><<<M/16,128,0,stream>>>IQ2DATA;
            else muse_iq::iq2mma<4,1,7,true><<<M/16,128,0,stream>>>IQ2DATA;
        } else if ((fast&64) && N>0 && N<=8 && K==19968 && M==6656) {
            // Optional compressed assistant. This shape is absent from
            // the target's IQ2_S weights. Its reduction order can change.
            muse_iq::iq2mma<4,1,7,true><<<M/16,128,0,stream>>>IQ2DATA;
        } else if ((fast&1) && N>0 && N<=8 && K==6656 && M>=4096) {
            if (M>=16384) muse_iq::iq2mma<2,1,8,true><<<M/16,64,0,stream>>>IQ2DATA;
            else muse_iq::iq2mma<4,1,4,true><<<M/16,128,0,stream>>>IQ2DATA;
        } else if ((fast&2) && N>8 && N<=16 && K==6656 && M>=4096) {
            if (M>=16384) muse_iq::iq2mma<1,2,14,true><<<M/16,32,0,stream>>>IQ2DATA;
            else muse_iq::iq2mma<4,2,4,true><<<M/16,128,0,stream>>>IQ2DATA;
        } else {
            muse_iq::iq2mma<1,1,16><<<dim3(M/16,(N+7)/8),32,0,stream>>>IQ2DATA;
        }
        #undef IQ2DATA
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const int wa=getenv("MUSE_KW") ? atoi(getenv("MUSE_KW")) : 0;
    static const int wb=getenv("MUSE_IW") ? atoi(getenv("MUSE_IW")) : 0;
    static const int im=getenv("MUSE_IM") ? atoi(getenv("MUSE_IM")) : 0;
    int warps=Aff?wa:wb;
    #define IQARGS ((const uint32_t*)w->data,px.get(),(float*)y->data,K,N,int(y->nb[1]/4))
    #define IQCALL(W,B) do{dim3 grid(M/16,(N+8*B-1)/(8*B)); \
        if constexpr(Aff){muse_iq::qk4<W,B><<<grid,32*W,0,stream>>>IQARGS;} \
        else if constexpr(XX){muse_iq::ixx<W,B><<<grid,32*W,0,stream>>>IQARGS;} \
        else if(im==1){muse_iq::iq3<W,B,1><<<grid,32*W,0,stream>>>IQARGS;} \
        else {muse_iq::iq3<W,B,0><<<grid,32*W,0,stream>>>IQARGS;} }while(false)
    if(N<=8){
        if(!warps)warps=M>=16384?2:M<4096?8:4;
        if constexpr (Aff && !Uniform) {
            if ((fast&32) && K==6656 && M==4096 && warps==4) {
                muse_iq::qk4<4,1,false,true><<<M/16,128,0,stream>>>IQARGS;
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if constexpr (!Aff && !Two) {
            static const bool verify8 = getenv("MUSE_VERIFY8") && atoi(getenv("MUSE_VERIFY8")) == 1;
            if (verify8 && (warps == 2 || warps == 4)) {
                if constexpr (XX) {
                    const bool one_col = N == 1 && (single & 4) && warps == 4 &&
                        ((M == 6656 && (K == 19968 || K == 4096)) || (M == 4096 && K == 6656));
                    const bool async_xx = N == 1 && gsq && muse_38f::supported_shape(K, M) &&
                        muse38kn::iq3::enabled_for(ctx, static_cast<const uint32_t *>(w->data));
                    if (async_xx) {
                        if (one_col) {
                            muse38kn::iq3::project<4, 1, true><<<M/16, 128, 0, stream>>>IQARGS;
                        } else if (warps == 2) {
                            muse38kn::iq3::project<2, 1><<<M/16, 64, 0, stream>>>IQARGS;
                        } else {
                            muse38kn::iq3::project<4, 1><<<M/16, 128, 0, stream>>>IQARGS;
                        }
                        muse38kn::iq3::report();
                    } else if (one_col) {
                        muse_iq::ixx<4,1,0,true,4><<<M/16,128,0,stream>>>IQARGS;
                    } else if (warps == 2) {
                        muse_iq::ixx<2,1,0,true><<<M/16,64,0,stream>>>IQARGS;
                    } else {
                        muse_iq::ixx<4,1,0,true><<<M/16,128,0,stream>>>IQARGS;
                    }
                    CUDA_CHECK(cudaGetLastError());
                    return;
                } else if (im == 1 && (K >= 16384 || M >= 16384)) {
                    if (N==1 && (single&16) && warps==4 && M==6656 && K==19968)
                        muse_iq::iq3_one<4,4><<<M/16,128,0,stream>>>IQARGS;
                    else if (warps == 2) muse_iq::iq3<2,1,1,true><<<M/16,64,0,stream>>>IQARGS;
                    else muse_iq::iq3<4,1,1,true><<<M/16,128,0,stream>>>IQARGS;
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
        }
        if(warps==1)IQCALL(1,1);
        else if(warps==2)IQCALL(2,1);
        else if(warps==8)IQCALL(8,1);
        else IQCALL(4,1);
    }else if(N<=16){
        if(M>=16384)IQCALL(2,2);
        else IQCALL(4,2);
    }else if constexpr(!Aff && !XX){
        // A full 64-prompt-token tile is available, so one warp can reuse all 16 rows across eight MMA column groups.
        if(N%64==0 && M>=6656 && im==1){
            muse_iq::iq3<1,8,1><<<dim3(M/16,stride/64),32,0,stream>>>IQARGS;
        }else{IQCALL(2,4);}
    }else{
        IQCALL(2,4);
    }
    #undef IQCALL
    #undef IQARGS
    CUDA_CHECK(cudaGetLastError());
}
}
