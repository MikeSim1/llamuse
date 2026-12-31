#pragma once
// Included exactly once by ggml-cuda.cu, in the same translation unit as
// muse_hook::mode. Its layout markers have translation-unit-local identity.
#include "../fusion/attention_projection.cu"
#include "weights.cuh"
#include <atomic>
#include "tensor.cuh"

namespace muse_next_graph {
inline void trace(unsigned bit, const char * path) {
    static std::atomic<unsigned> seen{0};
    if (!(seen.load(std::memory_order_relaxed)&bit) &&
        !(seen.fetch_or(bit,std::memory_order_relaxed)&bit))
        GGML_LOG_INFO("Muse next submitted %s\n",path);
}
inline bool matrix(const ggml_tensor * t) {
    return t && t->data && t->type==GGML_TYPE_F32 && t->ne[2]==1 && t->ne[3]==1 &&
        t->ne[0]>0 && t->ne[0]<=262144 && t->ne[1]>0 && t->ne[1]<=16 &&
        t->nb[0]==4 && t->nb[1]>=4*size_t(t->ne[0]) && t->nb[1]%4==0 &&
        !(reinterpret_cast<uintptr_t>(t->data)&3);
}
inline bool compatible(const ggml_tensor * w,const ggml_tensor * x,const ggml_tensor * y) {
    return w && w->data && !w->view_src && w->op==GGML_OP_NONE && w->ne[2]==1 && w->ne[3]==1 &&
        matrix(x) && matrix(y) && w->ne[0]==x->ne[0] && w->ne[1]==y->ne[0] &&
        x->ne[1]==y->ne[1] && x->data!=y->data && w->data!=y->data;
}
inline bool canonical_q4(const ggml_tensor * w) {
    return w->type==GGML_TYPE_Q4_K && !muse_hook::mode(w) && !w->extra && ggml_is_contiguous(w) &&
        w->ne[0]%256==0 && w->nb[0]==144 && w->nb[1]==size_t(w->ne[0]/256)*144 &&
        !std::strncmp(w->name,"blk.",4) && std::strstr(w->name,".attn_output.weight");
}
inline void projection(const ggml_tensor * w,const void * data,size_t pitch,bool q8,
                       ggml_tensor * y,cudaStream_t stream) {
    muse_iq2::q4k_projection_args a;
    a.weights=w->data; a.activations=data; a.output=static_cast<float *>(y->data);
    a.rows=int(y->ne[1]); a.input_width=int(w->ne[0]); a.output_width=int(w->ne[1]);
    a.weight_stride=w->nb[1]; a.activation_stride=pitch; a.output_stride=y->nb[1]/4;
    a.activation_format=q8 ? muse_iq2::cache_format::q8_0 : muse_iq2::cache_format::f32;
    CUDA_CHECK(muse_iq2::launch_q4k_project(a,stream));
}

inline bool kv_view(const ggml_tensor * t, muse_iq2::cache_view & v) {
    if (!t || !t->data || t->ne[3]!=1 || (t->ne[0]!=64 && t->ne[0]!=128) ||
        t->ne[1]<1 || t->ne[1]>8192 || t->ne[2]<1 || t->ne[2]>256 ||
        t->nb[0]!=ggml_type_size(t->type)) return false;
    switch (t->type) {
        case GGML_TYPE_Q8_0: v.format=muse_iq2::cache_format::q8_0; break;
        case GGML_TYPE_F16: v.format=muse_iq2::cache_format::f16; break;
        case GGML_TYPE_F32: v.format=muse_iq2::cache_format::f32; break;
        default: return false;
    }
    v.data=t->data; v.position_stride=t->nb[1]; v.head_stride=t->nb[2];
    return true;
}

inline bool flash(ggml_tensor * y, cudaStream_t stream) {
    const auto * q=y->src[0], * k=y->src[1], * v=y->src[2], * mask=y->src[3];
    muse_iq2::attention_args a;
    if (!q || !q->data || !y->data || y->src[4] || !kv_view(k,a.key) || !kv_view(v,a.value) ||
        q->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 || q->nb[0]!=4 || y->nb[0]!=4 ||
        q->ne[0]!=k->ne[0] || q->ne[1]<1 || q->ne[1]>16 || q->ne[2]<1 || q->ne[2]>256 ||
        q->ne[3]!=1 || y->ne[3]!=1 || k->ne[1]!=v->ne[1] || k->ne[2]!=v->ne[2] ||
        y->ne[0]!=v->ne[0] || y->ne[1]!=q->ne[2] || y->ne[2]!=q->ne[1] ||
        ((q->nb[1]|q->nb[2]|y->nb[1]|y->nb[2]|reinterpret_cast<uintptr_t>(q->data)|
          reinterpret_cast<uintptr_t>(y->data))&3)) return false;
    // GGML stores scale, max ALiBi bias, logit softcap, then precision.
    float params[3];
    std::memcpy(params,y->op_params,sizeof(params));
    if (params[1]!=0.f) return false;
    a.scale=params[0]; a.softcap=params[2];
    a.query=static_cast<const float *>(q->data); a.output=static_cast<float *>(y->data);
    a.queries=int(q->ne[1]); a.positions=int(k->ne[1]);
    a.query_heads=int(q->ne[2]); a.kv_heads=int(k->ne[2]);
    a.query_width=int(q->ne[0]); a.value_width=int(v->ne[0]);
    a.query_stride=q->nb[1]/4; a.query_head_stride=q->nb[2]/4;
    a.output_stride=y->nb[2]/4; a.output_head_stride=y->nb[1]/4;
    if (mask) {
        if (!mask->data || mask->ne[0]!=a.positions || mask->ne[1]<a.queries ||
            (mask->ne[2]!=1 && mask->ne[2]!=a.query_heads) || mask->ne[3]!=1) return false;
        if (mask->type==GGML_TYPE_F16) a.mask_f16=static_cast<const uint16_t *>(mask->data);
        else if (mask->type==GGML_TYPE_F32) a.mask=static_cast<const float *>(mask->data);
        else return false;
        const size_t size=a.mask ? 4 : 2;
        if (mask->nb[0]!=size || mask->nb[1]%size || mask->nb[2]%size ||
            reinterpret_cast<uintptr_t>(mask->data)%size) return false;
        a.mask_stride=mask->nb[1]/size;
        a.mask_head_stride=mask->ne[2]==1 ? 0 : mask->nb[2]/size;
    }
    if (!muse_iq2::supports_attention(a)) return false;
    CUDA_CHECK(muse_iq2::launch_attention(a,stream));
    trace(attention,"attention");
    return true;
}
} // namespace muse_next_graph

bool muse_next_graph_dispatch(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, bool capturing) {
    using namespace muse_next_graph;
    const unsigned bits=flags();
    auto * y=graph->nodes[i];
    if (muse_next_has_native_plan()) {
        for (int s=0; s<GGML_MAX_SRC; ++s) {
            auto * t=y->src[s];
            if (!t || t->type!=GGML_TYPE_IQ2_S) continue;
            if (t->view_src && muse_native::live(t->view_src))
                GGML_ABORT("Native IQ2 view cannot enter CUDA dispatch");
            if (muse_native::live(t) && (ctx.device!=0 || s!=0 || y->op!=GGML_OP_MUL_MAT))
                GGML_ABORT("Native IQ2 weights require a CUDA0 matrix product");
        }
    }
    if (ctx.device!=0) return false;
    if (y->op==GGML_OP_MUL_MAT && y->src[0] && y->src[0]->type==GGML_TYPE_IQ2_S) {
        if (ggml_cuda_internal_async_reads(ctx,y)) return false;
        const auto * w=y->src[0], * x=y->src[1];
        const bool native=muse_native::live(w);
        if (tensor_mode() && compatible(w,x,y) &&
            try_tensor(ctx,w,x,y,native)) return true;
        if (native) {
            // Native bytes must never fall through to the ordinary IQ2
            // kernels. This decoder handles prefill and BF16 activations.
            muse_native::run(ctx,w,x,y);
            report_tensor(0,true,false);
            return true;
        }
    }
    if (!bits) return false;
    if (y->op!=GGML_OP_MUL_MAT && y->op!=GGML_OP_FLASH_ATTN_EXT) return false;
    if (ggml_cuda_internal_async_reads(ctx,y)) return false;
    if (y->op==GGML_OP_FLASH_ATTN_EXT) return (bits&attention) && flash(y,ctx.stream());
    const auto * w=y->src[0], * x=y->src[1];
    if (!compatible(w,x,y)) return false;
    if ((bits&q4) && canonical_q4(w)) {
        projection(w,x->data,x->nb[1],false,y,ctx.stream());
        trace(q4,"canonical Q4_K projection");
        return true;
    }
    if ((bits&(packed|head)) && project(ctx,w,x,y,capturing)) {
        if (w->type==GGML_TYPE_IQ2_S) trace(packed,"packed IQ2_S projection");
        else trace(head,"split IQ3_S vocabulary");
        return true;
    }
    return false;
}

// This is called inside GGML's existing fusion eligibility region. The normal
// nodes_to_skip path still handles dependency checks, joins and trace logging.
int muse_next_gate_fuse(ggml_backend_cuda_context & ctx,ggml_cgraph * graph,int i) {
    using namespace muse_next_graph;
    const unsigned bits=flags();
    if (!(bits&gate) || ctx.device!=0 || i+1>=graph->n_nodes) return 0;
    auto * sig=graph->nodes[i], * mul=graph->nodes[i+1];
    if (sig->op!=GGML_OP_UNARY || ggml_get_unary_op(sig)!=GGML_UNARY_OP_SIGMOID ||
        sig->type!=GGML_TYPE_F32 || mul->op!=GGML_OP_MUL || !matrix(mul) || !matrix(sig->src[0]) ||
        ggml_cuda_internal_async_reads(ctx,mul)) return 0;
    const auto * value=mul->src[0]==sig ? mul->src[1] : mul->src[1]==sig ? mul->src[0] : nullptr;
    const auto * logits=sig->src[0];
    if (value==sig || !matrix(value) || !ggml_are_same_shape(value,mul) ||
        !ggml_are_same_shape(logits,mul) || mul->ne[0]%32 || mul->ne[0]<1024 ||
        !ggml_can_fuse_subgraph(graph,i,{GGML_OP_UNARY,GGML_OP_MUL},{i+1})) return 0;
    muse_iq2::gate_pack_args a;
    a.rows=int(mul->ne[1]); a.columns=int(mul->ne[0]);
    a.attention=static_cast<const float *>(value->data); a.attention_stride=value->nb[1]/4;
    a.gate=static_cast<const float *>(logits->data); a.gate_stride=logits->nb[1]/4;
    auto * mm=i+2<graph->n_nodes ? graph->nodes[i+2] : nullptr;
    if ((bits&(q4|q8_gate))==(q4|q8_gate) && mm && mm->op==GGML_OP_MUL_MAT &&
        mm->src[1]==mul && compatible(mm->src[0],mul,mm) && canonical_q4(mm->src[0]) &&
        !ggml_cuda_internal_async_reads(ctx,mm) &&
        ggml_can_fuse_subgraph(graph,i,{GGML_OP_UNARY,GGML_OP_MUL,GGML_OP_MUL_MAT},{i+2})) {
        a.packed_stride=size_t(a.columns/32)*muse_iq2::q8_0_block_bytes;
        ggml_cuda_pool_alloc<uint32_t> scratch(ctx.pool(),(a.packed_stride*a.rows+3)/4);
        a.output_q8_0=scratch.get();
        CUDA_CHECK(muse_iq2::launch_gate_pack(a,ctx.stream()));
        projection(mm->src[0],scratch.get(),a.packed_stride,true,mm,ctx.stream());
        trace(q8_gate,"sigmoid gate with Q8_0 packing and Q4_K projection");
        return 2;
    }
    if (mul->data==logits->data || mul->data==value->data) return 0;
    a.output_f32=static_cast<float *>(mul->data); a.output_stride=mul->nb[1]/4;
    CUDA_CHECK(muse_iq2::launch_gate_pack(a,ctx.stream()));
    trace(gate,"FP32 sigmoid gate");
    return 1;
}
