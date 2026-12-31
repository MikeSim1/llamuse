#pragma once
namespace muse_iq {
// Both projections consume the very same normalized activation, the same
// rounding rules, and the same 26 packed groups. A second Z plane writes
// the other result. Each CTA keeps the ordinary two-warp summation order.
template<bool Two,int Bound,bool Single=false>
__global__ void __launch_bounds__(64,Bound) gate_up(
        const U * w0,const U * w1,const U * x,float * y0,float * y1,int n) {
    const auto * w=blockIdx.z ? w1 : w0;
    float * y=blockIdx.z ? y1 : y0;
    if constexpr (Two) iq2_body<2,1,true,Single>(w,x,y,6656,n,19968,false);
    else iq3_body<2,1,1,true,Single>(w,x,y,6656,n,19968);
}
template<int Kind>
__device__ __forceinline__ void gate_up_projection(const U * w, const U * x, float * y, int n) {
    if constexpr (Kind == 3) {
        iq3_body<2,1,1,true>(w,x,y,6656,n,19968);
    } else if constexpr (Kind == 5) {
        iq2_body<2,1,true>(w,x,y,6656,n,19968,false);
    } else {
        static_assert(Kind == 7);
        ixx_body<2,1,true,false>(w,x,y,6656,n,19968);
    }
}

template<int Kind0, int Kind1>
__global__ void __launch_bounds__(64,12) gate_up_mixed(
        const U * w0, const U * w1, const U * x0, const U * x1, float * y0,float * y1,int n) {
    if (blockIdx.z == 0) {
        gate_up_projection<Kind0>(w0,x0,y0,n);
    } else {
        gate_up_projection<Kind1>(w1,x1,y1,n);
    }
}

}
#ifndef MUSE_GATE_FIXTURE
#include "muse-38f-pair.cuh"
namespace muse_hook {
bool run_gate_up(ggml_backend_cuda_context &ctx,ggml_tensor * first, ggml_tensor * second,
                 int kind, int other_kind, int which) {
    auto * x=first->src[1];
    auto * w0=first->src[0];
    auto * w1=second->src[0];
    const auto cc=ggml_cuda_info().devices[ctx.device].cc;
    // Both layout IDs come from the graph dispatcher. Its marker addresses
    // are local to the translation unit that registered the packed tensors.
    const bool mixed = fused_38d_enabled() && (kind != other_kind || kind == 7);
    const bool gsq = fused_38d_enabled() && muse_38f::enabled() && w0 && w1 &&
        muse_38f::allowed(w0->type) && muse_38f::allowed(w1->type) &&
        muse_38f::target(w0) && muse_38f::target(w1);
    if (gsq && (which & 3) == 3 && muse_38f::ffn::run(ctx, first, second, kind, other_kind)) return true;
    const auto matches = [](int packed_kind, ggml_type type) {
        return (packed_kind == 3 && type == GGML_TYPE_IQ3_S) ||
               (packed_kind == 5 && type == GGML_TYPE_IQ2_S) ||
               (packed_kind == 7 && type == GGML_TYPE_IQ3_XXS);
    };
    if (ctx.device!=0 || cc!=GGML_CUDA_CC_AMPERE_GA10X ||
        (!mixed && kind != 3 && kind != 5) ||
        !x || !w0 || !w1 || second->src[1]!=x || first->src[2] || second->src[2] ||
        x->ne[0]!=6656 || x->ne[1]<1 || x->ne[1]>(gsq ? 16 : 8) || !ggml_is_matrix(x) ||
        x->type!=GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        !(first->flags & GGML_TENSOR_FLAG_COMPUTE) || !(second->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_are_same_shape(first,second) || !ggml_are_same_shape(w0,w1) ||
        w0->ne[0]!=6656 || w0->ne[1]!=19968 || !ggml_is_matrix(w0) ||
        first->ne[0]!=19968 || first->ne[1]!=x->ne[1] || !ggml_is_matrix(first) ||
        !ggml_is_contiguous(first) || !ggml_is_contiguous(second) ||
        first->type!=GGML_TYPE_F32 || second->type!=GGML_TYPE_F32 ||
        !matches(kind,w0->type) || !matches(other_kind,w1->type)) return false;
    if (!(std::strstr(w0->name,".ffn_gate.weight") && std::strstr(w1->name,".ffn_up.weight")) &&
        !(std::strstr(w1->name,".ffn_gate.weight") && std::strstr(w0->name,".ffn_up.weight"))) return false;
    const uintptr_t lo=reinterpret_cast<uintptr_t>(first->data),hi=reinterpret_cast<uintptr_t>(second->data);
    if (!lo || !hi || (lo>hi ? lo-hi : hi-lo)<ggml_nbytes(first)) return false;
    static const int accel=std::getenv("MUSE_IQ2_ACCEL") ? std::atoi(std::getenv("MUSE_IQ2_ACCEL")) : 0;
    static const bool verify=std::getenv("MUSE_VERIFY8") && std::atoi(std::getenv("MUSE_VERIFY8"))==1 &&
        std::getenv("MUSE_IM") && std::atoi(std::getenv("MUSE_IM"))==1 && !std::getenv("MUSE_IW");
    const auto allowed = [=](int type) {
        return type == 5 ? ((accel & 16) && (which & 2)) : (verify && (which & 1));
    };
    if (!allowed(kind) || !allowed(other_kind)) return false;
    if (gsq && x->ne[1] >= 2) {
        const int n = int(x->ne[1]);
        const bool both_orders = (kind == 7) != (other_kind == 7);
        const size_t words = size_t((n+7)/8) * (6656/256) * 576;
        ggml_cuda_pool_alloc<uint32_t> activation(ctx.pool(), words * (both_orders ? 2 : 1));
        auto * primary = activation.get();
        auto * alt = both_orders ? primary + words : nullptr;
        auto stream = ctx.stream();
        muse_38f::pack((const float *)x->data, nullptr, primary, alt, 6656, n, 6656,
                       kind == 7 && other_kind == 7, false, stream);
        CUDA_CHECK(cudaGetLastError());
        const auto * packed0 = static_cast<const uint32_t *>(w0->data);
        const auto * packed1 = static_cast<const uint32_t *>(w1->data);
        const bool async_xx = (kind == 7 || other_kind == 7) &&
            (kind != 7 || muse38kn::iq3::enabled_for(ctx, packed0)) &&
            (other_kind != 7 || muse38kn::iq3::enabled_for(ctx, packed1));
        muse_38f::pair(kind, other_kind, packed0, packed1,
                       both_orders && kind == 7 ? alt : primary,
                       both_orders && other_kind == 7 ? alt : primary,
                       (float *)first->data, (float *)second->data, n, stream, async_xx);
        CUDA_CHECK(cudaGetLastError());
        if (async_xx) muse38kn::iq3::report();
        muse_38f::audit(w0, n, async_xx && kind == 7 ? "streamed-iq3-xxs-pair" : "packed-pair");
        muse_38f::audit(w1, n, async_xx && other_kind == 7 ? "streamed-iq3-xxs-pair" : "packed-pair");
        if (n > 8) {
            static const bool seen = [] { GGML_LOG_INFO("Muse 38f paired FFN 16 active\n"); return true; }();
            (void)seen;
        } else {
            static const bool seen = [] { GGML_LOG_INFO("Muse 38f paired FFN 8 active\n"); return true; }();
            (void)seen;
        }
        return true;
    }
    if (mixed) {
        if (x->ne[1] < 2) return false;
        // IQ3_XXS consumes the same quantized activation with a different byte order.
        constexpr int groups = 26;
        constexpr int panel_words = groups * 576;
        const int n = int(x->ne[1]);
        auto stream = ctx.stream();
        const bool both_orders = (kind == 7) != (other_kind == 7);
        ggml_cuda_pool_alloc<uint32_t> activation(ctx.pool(), both_orders ? 2*panel_words : panel_words);
        uint32_t * primary = activation.get();
        const uint32_t * xx = both_orders ? primary + panel_words : primary;
        if (both_orders) {
            muse_iq::act<float,false,false,false,false,true><<<dim3(8,groups),64,0,stream>>>(
                (const float *) x->data, primary, 6656, n, 6656, nullptr, primary + panel_words);
        } else if (kind == 7) {
            muse_iq::act<float,false,true><<<dim3(8,groups),64,0,stream>>>(
                (const float *) x->data, primary, 6656, n, 6656);
        } else {
            muse_iq::act<float><<<dim3(8,groups),64,0,stream>>>(
                (const float *) x->data, primary, 6656, n, 6656);
        }
        // Order type pairs once so both graph orders use the same kernel.
        const uint32_t * wa = (const uint32_t *) w0->data, * wb = (const uint32_t *) w1->data;
        float * ya = (float *) first->data, * yb = (float *) second->data;
        if (kind > other_kind) {
            std::swap(wa, wb);
            std::swap(ya, yb);
        }
        const dim3 grid(19968/16,1,2);
        const int pair = std::min(kind, other_kind)*10 + std::max(kind, other_kind);
        switch (pair) {
            case 35:
                muse_iq::gate_up_mixed<3,5><<<grid,64,0,stream>>>(wa,wb,primary,primary,ya,yb,n);
                break;
            case 37:
                muse_iq::gate_up_mixed<3,7><<<grid,64,0,stream>>>(wa,wb,primary,xx,ya,yb,n);
                break;
            case 57:
                muse_iq::gate_up_mixed<5,7><<<grid,64,0,stream>>>(wa,wb,primary,xx,ya,yb,n);
                break;
            case 77:
                muse_iq::gate_up_mixed<7,7><<<grid,64,0,stream>>>(wa,wb,xx,xx,ya,yb,n);
                break;
            default:
                GGML_ABORT("Unsupported shared FFN projection types");
        }
        CUDA_CHECK(cudaGetLastError());
        static const bool seen = [] {
            GGML_LOG_INFO("Muse 38d shared mixed-quant FFN projections active\n");
            return true;
        }();
        (void) seen;
        return true;
    }
    auto stream=ctx.stream();
    const int n=int(x->ne[1]);
    ggml_cuda_pool_alloc<uint32_t> px(ctx.pool(),26*576);
    muse_iq::act<float><<<dim3(8,26),64,0,stream>>>((const float*)x->data,px.get(),6656,n,6656);
    const dim3 grid(19968/16,1,2);
    #define MUSE_GU_ARGS ((const uint32_t*)w0->data,(const uint32_t*)w1->data,px.get(),(float*)first->data,(float*)second->data,n)
    static const int single = std::getenv("MUSE_SINGLE") ? std::atoi(std::getenv("MUSE_SINGLE")) : 0;
    if (n==1 && (single & (kind==3 ? 1 : 2))) {
        if (kind==3) muse_iq::gate_up<false,16,true><<<grid,64,0,stream>>>MUSE_GU_ARGS;
        else muse_iq::gate_up<true,16,true><<<grid,64,0,stream>>>MUSE_GU_ARGS;
        static const bool once=[] { GGML_LOG_INFO("Muse single-token FFN projections active\n"); return true; }();
        (void)once;
    } else if (kind==3) muse_iq::gate_up<false,12><<<grid,64,0,stream>>>MUSE_GU_ARGS;
    else muse_iq::gate_up<true,14><<<grid,64,0,stream>>>MUSE_GU_ARGS;
    #undef MUSE_GU_ARGS
    CUDA_CHECK(cudaGetLastError());
    static const bool seen=[] {
        GGML_LOG_INFO("Muse shared FFN gate and up projection active\n");
        return true;
    }();
    (void)seen;
    return true;
}
}
#endif
