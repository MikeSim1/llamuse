#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "gpu-dp.cuh"
#include "dp-fast.cuh"
#include "muse-q4-pairs.hpp"
#include "muse-hook.cuh"
#include <cuda_bf16.h>
#include "iq-run.cuh"
#include "muse-gate-up.cuh"
#include "muse-38kn-ffn.cuh"
#include "muse-38kn-cross-layer-dispatch.cuh"
#include "../muse-38kn.h"
#include "idp-run.cuh"
namespace muse_hook {
bool packed_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                   ggml_tensor * output, int gate_kind, int up_kind) {
    const auto * x = gate->src[1];
    const auto * gate_weight = gate->src[0];
    const auto * up_weight = up->src[0];
    const int tokens = int(output->ne[1]);
    if (!x || x != up->src[1] || !muse38kn::ffn::matching_packed_pair(gate_kind, up_kind, tokens) ||
        !muse_38f::canonical(ctx, gate_weight, x, gate) || !muse_38f::canonical(ctx, up_weight, x, up) ||
        !muse_38f::ffn::matches(gate_kind, gate_weight->type) || !muse_38f::ffn::matches(up_kind, up_weight->type) ||
        !muse_38f::ffn::siblings(gate_weight->name, up_weight->name) ||
        !ggml_are_same_shape(output, gate) || !ggml_are_same_shape(output, up) || output->ne[0] != muse_38f::ffn::M ||
        output->type != GGML_TYPE_F32 || !ggml_is_contiguous(output) || !output->data || output->view_src ||
        ((uintptr_t(gate_weight->data) | uintptr_t(up_weight->data)) & 15u) ||
        (uintptr_t(output->data) & 3u)) {
        return false;
    }
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    for (const auto * t : {x, gate_weight, up_weight, static_cast<const ggml_tensor *>(output)}) {
        if (!t->buffer || ggml_backend_buffer_get_type(t->buffer) != buft) {
            return false;
        }
    }
    if (muse_38f::ffn::overlap(output, gate_weight) || muse_38f::ffn::overlap(output, up_weight)) {
        return false;
    }
    // The separate pack launch finishes reading x before output is written.
    const bool dual = (gate_kind == 7) != (up_kind == 7);
    const int width = int(x->ne[0]);
    const size_t words = size_t((tokens + 7)/8) * (width/256) * 576;
    ggml_cuda_pool_alloc<uint32_t> activation(ctx.pool(), words * (dual ? 2 : 1));
    auto * primary = activation.get();
    auto * alternate = dual ? primary + words : nullptr;
    const auto stream = ctx.stream();
    muse_38f::pack(static_cast<const float *>(x->data), nullptr, primary, alternate, width,
                   tokens, width, gate_kind == 7 && up_kind == 7, false, stream);
    CUDA_CHECK(cudaGetLastError());
    const auto * gate_words = static_cast<const uint32_t *>(gate_weight->data);
    const auto * up_words = static_cast<const uint32_t *>(up_weight->data);
    const bool async_xx = (gate_kind == 7 || up_kind == 7) &&
        (gate_kind != 7 || muse38kn::iq3::enabled_for(ctx, gate_words)) &&
        (up_kind != 7 || muse38kn::iq3::enabled_for(ctx, up_words));
    muse38kn::ffn::launch_swiglu(gate_kind, up_kind, gate_words, up_words,
        dual && gate_kind == 7 ? alternate : primary, dual && up_kind == 7 ? alternate : primary,
        static_cast<float *>(output->data), width, tokens, int(output->ne[0]), stream, async_xx);
    CUDA_CHECK(cudaGetLastError());
    if (async_xx) {
        muse38kn::iq3::report();
    }
    muse_38f::audit(gate_weight, tokens, "packed-swiglu");
    muse_38f::audit(up_weight, tokens, "packed-swiglu");
    static const bool logged = [] {
        GGML_LOG_INFO("Muse 38k-next packed FFN projection and SwiGLU active\n");
        return true;
    }();
    (void)logged;
    return true;
}
// Quantize sigmoid(gate)*attention in place of the normal activation
// pass. The materialized gate and product must have no other consumers.
bool attention_gate(ggml_backend_cuda_context &ctx,const ggml_tensor * sig,const ggml_tensor * mul,
                    ggml_tensor * dst,int kind) {
    const bool gsq = muse_38f::enabled() && muse_38f::packed_kind(kind) && sig->ne[1] >= 2 &&
        dst->src[0] && muse_38f::allowed(dst->src[0]->type) && muse_38f::target(dst->src[0]);
    static const int pairs = std::getenv("MUSE_PAIR") ? std::atoi(std::getenv("MUSE_PAIR")) : 0;
    const int pair_bit = kind == 4 ? 8 : kind == 7 ? 2 : kind == 3 ? 1 : 0;
    const bool wide = muse38kn::enabled(7) && muse_38f::enabled() &&
        sig->ne[1] >= 64 && sig->ne[1] <= 512 && sig->ne[1] % 64 == 0 &&
        (kind == 5 || (pairs & pair_bit)) && dst->src[0] &&
        muse_38f::allowed(dst->src[0]->type) && muse_38f::target(dst->src[0]);
    if (ctx.device!=0 || ggml_cuda_info().devices[0].cc!=GGML_CUDA_CC_AMPERE_GA10X ||
        (!gsq && !wide && kind!=3 && kind!=4 && kind!=7) || ggml_get_unary_op(sig)!=GGML_UNARY_OP_SIGMOID ||
        dst->src[1]!=mul || dst->src[2] || (dst->flags & GGML_TENSOR_FLAG_COMPUTE)==0 ||
        (mul->flags & GGML_TENSOR_FLAG_COMPUTE)==0) return false;
    const auto * gate=sig->src[0];
    const auto * attn=mul->src[1]==sig ? mul->src[0] : mul->src[0]==sig ? mul->src[1] : nullptr;
    const auto * w=dst->src[0];
    if (!gate || !attn || !w || !std::strstr(w->name,".attn_output.weight") ||
        gate->ne[0]!=4096 || gate->ne[1]<1 || gate->ne[1]>(wide ? 512 : gsq ? 16 : 8) || !ggml_is_matrix(gate) ||
        w->ne[0]!=4096 || w->ne[1]!=6656 || !ggml_is_matrix(w) ||
        !ggml_are_same_shape(gate,attn) || !ggml_are_same_shape(gate,sig) || !ggml_are_same_shape(gate,mul) ||
        dst->ne[0]!=6656 || dst->ne[1]!=gate->ne[1] || !ggml_is_matrix(dst) ||
        gate->type!=GGML_TYPE_F32 || sig->type!=GGML_TYPE_F32 || attn->type!=GGML_TYPE_F32 ||
        mul->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(gate) || !ggml_is_contiguous(attn) || !ggml_is_contiguous(dst) ||
        ((uintptr_t(gate->data)|uintptr_t(attn->data))&15u)) return false;
    if (wide) {
        const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
        const ggml_tensor * output = dst;
        for (const auto * t : {gate, attn, w, output}) {
            if (!t->data || !t->buffer || ggml_backend_buffer_get_type(t->buffer) != buft) {
                return false;
            }
        }
        if (muse_38f::ffn::overlap(w, dst)) {
            return false;
        }
    }
    // The packed scratch is private to the stream. Complete its reads
    // before writing dst, which may alias one of the original operands.
    if (kind==3) run_iq<false>(ctx,w,gate,dst,attn,true);
    if (kind==5) run_iq<false,false,true>(ctx,w,gate,dst,attn,true);
    if (kind==4) run_iq<true>(ctx,w,gate,dst,attn,true);
    if (kind==7) run_iq<false,true>(ctx,w,gate,dst,attn,true);
    static const bool seen=[] {
        GGML_LOG_INFO("Muse attention sigmoid and activation fusion active\n");
        return true;
    }();
    (void)seen;
    if (wide) {
        static const bool logged = [] {
            GGML_LOG_INFO("Muse 38k-next wide attention gate and projection active\n");
            return true;
        }();
        (void)logged;
    }
    return true;
}
template<bool Enc,bool Paired=false> void run_dp2(ggml_backend_cuda_context &ctx, const ggml_tensor*w,const ggml_tensor*x,ggml_tensor*y,const ggml_tensor *up=nullptr){
    const int N=(int)x->ne[1],M=(int)w->ne[1],K=(int)w->ne[0];
    const int stride=(N<=1?1:N<=2?2:N<=4?4:((N+7)/8)*8);
    auto stream=ctx.stream();
    ggml_cuda_pool_alloc<int> px(ctx.pool(),stride*(K/4));
    ggml_cuda_pool_alloc<float> ds(ctx.pool(),stride*(K/32+K/256));
    if (N==8) {
        if (up) {
            muse_gpu::prepif<float,true,true><<<dim3(8,K/256),64,0,stream>>>(
                (const float*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/4,(const float*)up->data);
        } else if(x->type==GGML_TYPE_F32){
            muse_gpu::prepif<float,true><<<dim3(8,K/256),64,0,stream>>>((const float*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/4);
        } else if(x->type==GGML_TYPE_BF16){
            muse_gpu::prepif<__nv_bfloat16,true><<<dim3(8,K/256),64,0,stream>>>((const __nv_bfloat16*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/2);
        } else GGML_ABORT("Unsupported Muse activation");
        if constexpr (Paired) {
            static_assert(!Enc);
            static const bool reported=[](){fprintf(stderr,"Muse paired Q4 draft active\n");return true;}();
            (void)reported;
            static const int bits=getenv("MUSE_Q4_BIAS") ? atoi(getenv("MUSE_Q4_BIAS")) : 0;
            #define MUSE_TURING_PAIR(W,B) muse_gpu::q4_vec8<W,false,true,true,B><<<M/16,32*W,0,stream>>>((const uint8_t*)w->data,px.get(),ds.get(),(float*)y->data,K,M,N,stride,int(y->nb[1]/4))
            if (M>=16384) {
                if (bits&1) MUSE_TURING_PAIR(2,true); else MUSE_TURING_PAIR(2,false);
            } else {
                if (bits&2) MUSE_TURING_PAIR(4,true); else MUSE_TURING_PAIR(4,false);
            }
            #undef MUSE_TURING_PAIR
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if constexpr (!Enc) {
            static const bool use_streaming=getenv("MUSE_TURING_Q4") && atoi(getenv("MUSE_TURING_Q4"))!=0;
            if (use_streaming) {
                if (M>=16384) { muse_gpu::q4_vec8<2,false,true><<<M/16,64,0,stream>>>((const uint8_t*)w->data,px.get(),ds.get(),(float*)y->data,K,M,N,stride,int(y->nb[1]/4)); }
                else { muse_gpu::q4_vec8<4,false,true><<<M/16,128,0,stream>>>((const uint8_t*)w->data,px.get(),ds.get(),(float*)y->data,K,M,N,stride,int(y->nb[1]/4)); }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if(M>=16384){ muse_gpu::q4_vec8<2,Enc><<<M/16,64,0,stream>>>((const uint8_t*)w->data,px.get(),ds.get(),(float*)y->data,K,M,N,stride,int(y->nb[1]/4)); }
        else { muse_gpu::q4_vec8<4,Enc><<<M/16,128,0,stream>>>((const uint8_t*)w->data,px.get(),ds.get(),(float*)y->data,K,M,N,stride,int(y->nb[1]/4)); }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if(x->type==GGML_TYPE_F32){
        muse_gpu::prepif<<<dim3(stride,K/256),64,0,stream>>>((const float*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/4);
    } else if(x->type==GGML_TYPE_BF16){
        muse_gpu::prepif<<<dim3(stride,K/256),64,0,stream>>>((const __nv_bfloat16*)x->data,px.get(),ds.get(),K,N,(int)x->nb[1]/2);
    } else GGML_ABORT("Unsupported Muse activation");
    #define LAUNCH(W,B) muse_gpu::q4f<W,B,Enc,Paired><<<dim3(M/16,(N+B-1)/B),32*W,0,stream>>>((const uint8_t*)w->data,px.get(),ds.get(),(float*)y->data,K,M,N,stride,int(y->nb[1]/4))
    if(N==1){ LAUNCH(4,1); }
    else if(N==2){ LAUNCH(4,2); }
    else if(N<=4){ LAUNCH(4,4); }
    else if(N<=6){ LAUNCH(4,6); }
    else if(M>=16384){ LAUNCH(2,8); }
    else{ LAUNCH(4,8); }
    #undef LAUNCH
    CUDA_CHECK(cudaGetLastError());
}
// Merge dense SwiGLU into the activation quantizer for full 64-column tiles on Ampere.
// Both inputs must be contiguous aligned FP32 outputs of the layer projections.
bool gated(ggml_backend_cuda_context &ctx,const ggml_tensor *glu,ggml_tensor *y,int kind) {
    static const bool large_gate = getenv("MUSE_PP_GATE") != nullptr;
    const auto tokens = glu->ne[1];
    static const bool small_gate = getenv("MUSE_IQ2_ACCEL") && (atoi(getenv("MUSE_IQ2_ACCEL")) & 8);
    const bool packed_iq2 = kind == 5 && ctx.device == 0 && fused_38d_enabled();
    const bool decode_panel = small_gate && ctx.device == 0 &&
            ((tokens == 8 || tokens == 16) || (fused_38d_enabled() && tokens >= 2 && tokens <= 16)) &&
            glu->ne[0] == 19968 && y->ne[0] == 6656;
    const bool full_panel = decode_panel || tokens == 64 ||
        (large_gate && tokens > 64 && tokens % 64 == 0);
    if (ctx.device==1) {
        if ((kind!=1 && kind!=2 && kind!=6) || ggml_get_glu_op(glu)!=GGML_GLU_OP_SWIGLU ||
            glu->ne[0]!=19968 || glu->ne[1]!=8 || glu->ne[2]!=1 || glu->ne[3]!=1 ||
            y->type!=GGML_TYPE_F32 || y->ne[0]!=6656 || y->ne[1]!=8 ||
            !ggml_is_contiguous(y) || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !(y->flags & GGML_TENSOR_FLAG_COMPUTE)) return false;
        const ggml_tensor *gate=glu->src[0], *up=glu->src[1], *w=y->src[0];
        if (!gate || !up || !w || gate->type!=GGML_TYPE_F32 || up->type!=GGML_TYPE_F32 ||
            w->ne[0]!=19968 || w->ne[1]!=6656 ||
            !ggml_are_same_shape(gate,glu) || !ggml_are_same_shape(up,glu) ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(up)) return false;
        // The alternative IQ3 warp counts use a different input layout.
        if (kind==6 && getenv("MUSE_DPW") && atoi(getenv("MUSE_DPW"))!=0) return false;
        if (kind==1) {
            if(muse_q4_pairs::enabled()) run_dp2<false,true>(ctx,w,gate,y,up);
            else run_dp2<false>(ctx,w,gate,y,up);
        }
        if (kind==2) run_dp2<true>(ctx,w,gate,y,up);
        if (kind==6) run_idp<false>(ctx,w,gate,y,up);
        static const bool seen=[](){fprintf(stderr,"Muse GTX SwiGLU input quantization fused\n");return true;}();
        (void)seen;
        return true;
    }
    if ((kind!=3 && kind!=4 && kind!=7 && !((kind==8 || packed_iq2) && decode_panel)) || ggml_get_glu_op(glu)!=GGML_GLU_OP_SWIGLU ||
        glu->ne[0]!=19968 || !full_panel || glu->ne[2]!=1 || glu->ne[3]!=1 ||
        y->type!=GGML_TYPE_F32 || y->ne[0]!=6656 || y->ne[1]!=tokens || !ggml_is_contiguous(y) ||
        (glu->flags & GGML_TENSOR_FLAG_OUTPUT) || (y->flags & GGML_TENSOR_FLAG_COMPUTE)==0) return false;
    const ggml_tensor *a=glu->src[0], *b=glu->src[1], *w=y->src[0];
    if (!a || !b || !w || a->type!=GGML_TYPE_F32 || b->type!=GGML_TYPE_F32 ||
        !ggml_are_same_shape(a,glu) || !ggml_are_same_shape(b,glu) ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        (reinterpret_cast<uintptr_t>(a->data)|reinterpret_cast<uintptr_t>(b->data))%16) return false;
    static const int pair = getenv("MUSE_PAIR") ? atoi(getenv("MUSE_PAIR")) : 0;
    if (!packed_iq2 && !(pair & (kind==4 ? 8 : kind==7 ? 2 : 1))) return false;
    if (decode_panel) {
        static const bool seen=[](){fprintf(stderr,"Muse joint SwiGLU verification active\n");return true;}();
        (void)seen;
    } else {
        static const bool seen=[](){fprintf(stderr,"Muse joint SwiGLU prefill active\n");return true;}();
        (void)seen;
    }
    if (kind==3) run_iq<false>(ctx,w,a,y,b);
    if (kind==4) run_iq<true>(ctx,w,a,y,b);
    if (kind==8) run_iq<true,false,false,true>(ctx,w,a,y,b);
    if (kind==7) run_iq<false,true>(ctx,w,a,y,b);
    if (packed_iq2) run_iq<false,false,true>(ctx,w,a,y,b);
    return true;
}
void run(ggml_backend_cuda_context &ctx,const ggml_tensor*w,const ggml_tensor*x,ggml_tensor*y,int kind){
    if(kind==8){run_iq<true,false,false,true>(ctx,w,x,y);return;}
    if(kind==7){run_iq<false,true>(ctx,w,x,y);return;}
    if(kind==5 && ctx.device==0){run_iq<false,false,true>(ctx,w,x,y);return;}
    if(kind==5){run_idp<true>(ctx,w,x,y);return;}
    if(kind==6){run_idp<false>(ctx,w,x,y);return;}
    if(kind==3){run_iq<false>(ctx,w,x,y);return;}
    if(kind==4){run_iq<true>(ctx,w,x,y);return;}
    GGML_ASSERT(w->type==GGML_TYPE_Q4_K && x->ne[0]==w->ne[0] && y->ne[0]==w->ne[1] && y->type==GGML_TYPE_F32);
    GGML_ASSERT(x->ne[2]==1 && x->ne[3]==1 && x->nb[0]==ggml_element_size(x));
    GGML_ASSERT(ctx.device==1 && (kind==1 || kind==2));
    if(kind==2) run_dp2<true>(ctx,w,x,y);
    else if(muse_q4_pairs::enabled()) run_dp2<false,true>(ctx,w,x,y);
    else run_dp2<false>(ctx,w,x,y);
}
}

#include "muse-upload.cuh"
