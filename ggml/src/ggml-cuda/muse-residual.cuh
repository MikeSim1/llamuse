#include "../muse-38l-tag.h"
#pragma once

#include "../muse-38kn.h"

#include "muse-38kn-cross-layer.cuh"

namespace muse38kn::cross_layer {
bool project(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
             const ggml_tensor * residual, const ggml_tensor * w2,
             ggml_tensor * sum, ggml_tensor * next, ggml_tensor * query, float eps, float eps2, int kind);
}

namespace muse_residual {
static int combine(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, bool allow_base) {
    if (ctx.device!=0 || ggml_cuda_info().devices[ctx.device].cc!=GGML_CUDA_CC_AMPERE_GA10X ||
        i+4>=graph->n_nodes) return 0;
    auto ** nodes=graph->nodes+i;
    const auto * norm=nodes[0];
    const auto tokens = norm->ne[1];
    const bool wide_residual = muse38kn::enabled(7);
    const bool cross_layer = muse38kn::enabled(35) && tokens >= 2 && tokens <= 16;
    if (norm->op!=GGML_OP_RMS_NORM || norm->ne[0]!=6656 || tokens<1 ||
        (!cross_layer && tokens > (wide_residual ? 512 : 8)) ||
        !ggml_is_matrix(norm) || !ggml_can_fuse_subgraph(graph,i,
          {GGML_OP_RMS_NORM,GGML_OP_MUL,GGML_OP_ADD,GGML_OP_RMS_NORM,GGML_OP_MUL},{i+2,i+4})) return 0;
    const auto * x=norm->src[0];
    auto * mul=nodes[1];
    auto * add=nodes[2];
    auto * rhs=nodes[3];
    auto * final_mul=nodes[4];
    if (mul->src[0]!=norm || add->src[0]!=mul || rhs->src[0]!=add || final_mul->src[0]!=rhs) return 0;
    const auto * residual=add->src[1];
    const auto * w=mul->src[1];
    const auto * w2=final_mul->src[1];
    auto aligned=[](const ggml_tensor * t) {
        return t && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && t->data &&
                (uintptr_t(t->data)%16)==0;
    };
    if (!aligned(w) || !aligned(w2) || !ggml_is_vector(w) || !ggml_is_vector(w2) ||
        w->ne[0]!=6656 || w2->ne[0]!=6656 || !std::strstr(w->name,"post") ||
        !aligned(x) || !aligned(residual) || !ggml_are_same_shape(x,norm) ||
        !ggml_are_same_shape(residual,norm)) return 0;
    for (int j=0;j<5;j++) {
        if (!aligned(nodes[j]) || !ggml_are_same_shape(norm,nodes[j]) ||
            ggml_cuda_internal_async_reads(ctx,nodes[j])) return 0;
    }
    const auto separate=[](const ggml_tensor * a,const ggml_tensor * b) {
        return uintptr_t(a->data)+ggml_nbytes(a)<=uintptr_t(b->data) ||
               uintptr_t(b->data)+ggml_nbytes(b)<=uintptr_t(a->data);
    };
    // Equal bases are safe for in-place updates. Partial aliases are not.
    for (const auto * dst : {add,final_mul}) {
        if (!separate(dst,w) || !separate(dst,w2) ||
            (!separate(dst,x) && dst->data!=x->data) ||
            (!separate(dst,residual) && dst->data!=residual->data)) return 0;
    }
    if (!separate(add,final_mul)) return 0;
    if (cross_layer && i + 5 < graph->n_nodes && !muse38l::tagged(nodes[5]->src[0]) &&
        ggml_can_fuse_subgraph(graph, i,
            {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT},
            {i+2, i+4, i+5}) &&
        !ggml_cuda_internal_async_reads(ctx, nodes[5]) &&
        muse38kn::cross_layer::project(ctx, x, w, residual, w2, add, final_mul, nodes[5],
            ggml_get_op_params_f32(norm, 0), ggml_get_op_params_f32(rhs, 0), muse_hook::mode(nodes[5]->src[0]))) {
        return 5;
    }
    if (!allow_base || tokens > (wide_residual ? 512 : 8)) return 0;
    muse38kn::cross_layer::norm_pair<><<<int(norm->ne[1]),1024,0,ctx.stream()>>>(
        (const float4 *)x->data,(const float4 *)w->data,(const float4 *)residual->data,(const float4 *)w2->data,
        (float4 *)add->data,(float4 *)final_mul->data,
        ggml_get_op_params_f32(norm,0),ggml_get_op_params_f32(rhs,0),6656,nullptr);
    CUDA_CHECK(cudaGetLastError());
    static const bool once=[] {
        GGML_LOG_INFO("Muse paired residual RMS normalization active\n");
        return true;
    }();
    (void)once;
    if (norm->ne[1] > 8) {
        static const bool wide = [] {
            GGML_LOG_INFO("Muse 38k-next wide paired residual RMS normalization active\n");
            return true;
        }();
        (void)wide;
    }
    return 4;
}
} // namespace muse_residual
