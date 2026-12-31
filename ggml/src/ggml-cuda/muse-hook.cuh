#pragma once
#include <cstring>
#include <cstdlib>
#include "muse-38f-plan.h"
#include "muse-38kn-weight.cuh"
namespace muse_hook {
inline char packed[9];
inline bool fused_38d_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("MUSE_LC_38D_FUSED");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
static int mode(const ggml_tensor *t) {
#ifdef MUSE_GRAPH_NATIVE_INTERFACE
    // Layout 8 belongs to the DFlash uniform projection.
    if (t && t->extra && muse_native::live(t)) return 9;
#endif
    if (muse38kn_weight::live(t)) return muse38kn_weight::mode_id;
    if(!t || !t->extra)return 0;
    return t->extra==packed+1 ? 1 : t->extra==packed+2 ? 2 : t->extra==packed+3 ? 3 : t->extra==packed+4 ? 4 : t->extra==packed+5 ? 5 : t->extra==packed+6 ? 6 : t->extra==packed+7 ? 7 : t->extra==packed+8 ? 8 : 0;
}
static int choose(const ggml_tensor*t,int dev){
#ifdef MUSE_GRAPH_NATIVE_INTERFACE
    if (muse_next_canonical_iq2(t,dev)) return 0;
#endif
    // Keep the allocation and upload decisions identical for canonical Q4_K.
    if (dev == 0 && t->type == GGML_TYPE_Q4_K && !t->view_src &&
        !strncmp(t->name, "blk.", 4) && strstr(t->name, ".attn_output.weight")) {
        static const bool canonical = [] {
            const char * flags = getenv("MUSE_NEXT_CUDA");
            if (!flags || !*flags) return false;
            char * end = nullptr;
            const auto bits = strtoul(flags,&end,10);
            return !*end && bits <= 63 && (bits & 4u);
        }();
        if (canonical) return 0;
    }
    static const int iq=getenv("MUSE_IQ")?atoi(getenv("MUSE_IQ")):0;
    static const int dp=getenv("MUSE_DP")?atoi(getenv("MUSE_DP")):0;
    if(dp && dev==1 && t->op==GGML_OP_NONE && !t->view_src && !strncmp(t->name,"blk.",4) &&
       t->ne[2]==1 && t->ne[3]==1 && t->ne[0]%256==0 && t->ne[1]%16==0 && ggml_is_contiguous(t)) {
        if((dp&1) && t->type==GGML_TYPE_IQ2_S)return 5;
        if((dp&2) && t->type==GGML_TYPE_IQ3_S)return 6;
    }
    if(iq && dev==0 && t->op==GGML_OP_NONE && !t->view_src &&
       t->ne[2]==1 && t->ne[3]==1 && t->ne[0]%256==0 && t->ne[1]%16==0 && ggml_is_contiguous(t)) {
        // Only the local DFlash2 assistant's uniform projections.
        // Never infer uniformity from the type. The uploader checks all
        // eight scale/minimum pairs in every block before the GPU sees it.
        static const int qat86=getenv("MUSE_QAT86")?atoi(getenv("MUSE_QAT86")):0;
        if (qat86 && t->type==GGML_TYPE_Q4_K) {
            const bool early=!strncmp(t->name,"blk.",4) && atoi(t->name+4)<5;
            const bool ff=early && strstr(t->name,".ffn_") && !strstr(t->name,"conv") &&
                ((t->ne[0]==6656 && t->ne[1]==19968) || (t->ne[0]==19968 && t->ne[1]==6656));
            const bool o=early && t->ne[0]==4096 && t->ne[1]==6656 && strstr(t->name,".attn_output.");
            const bool kv=early && t->ne[0]==6656 && t->ne[1]==1024 &&
                (strstr(t->name,".attn_k.") || strstr(t->name,".attn_v."));
            const bool fc=t->ne[0]==33280 && t->ne[1]==6656 && !strcmp(t->name,"fc.weight");
            if (((qat86&1) && (ff || o)) || ((qat86&2) && kv) || ((qat86&4) && fc))return 8;
        }
        const bool layer=!strncmp(t->name,"blk.",4) && t->ne[1]>=4096;
        if((iq&32) && t->type==GGML_TYPE_IQ3_S && t->ne[0]==6656 && t->ne[1]==202048 && !strcmp(t->name,"output.weight"))return 3;
        if((iq&16) && layer && t->type==GGML_TYPE_IQ2_S)return 5;
        if((iq&8) && layer && t->type==GGML_TYPE_IQ3_XXS)return 7;
        if((iq&1) && layer && t->type==GGML_TYPE_IQ3_S)return 3;
        if(t->type==GGML_TYPE_Q4_K && (((iq&2) && layer) || ((iq&4) && !strcmp(t->name,"output.weight"))))return 4;
    }
    if (t->op!=GGML_OP_NONE || t->type!=GGML_TYPE_Q4_K || t->view_src || t->ne[2]!=1 || t->ne[3]!=1 ||
        t->ne[0]%256 || t->ne[1]%16 || !ggml_is_contiguous(t)) return 0;
    if (strncmp(t->name,"blk.",4)!=0 && strcmp(t->name,"output.weight") && strcmp(t->name,"fc.weight"))return 0;
    // Only the verified DFlash model's uniform Q4_K matrices are eligible.
    // Host packing checks the scale condition for every block.
    static const int draft_pack=getenv("MUSE_QAT1")?atoi(getenv("MUSE_QAT1")):0;
    if (dev!=1 || (draft_pack!=1 && draft_pack!=2))return 0;
    const int m=draft_pack;
    const int il=!strncmp(t->name,"blk.",4)?atoi(t->name+4):52;
    const bool ffn=il<5 && strstr(t->name,".ffn_") && !strstr(t->name,"conv");
    const bool kv=il<5 && t->ne[1]==1024 && (strstr(t->name,".attn_k.") || strstr(t->name,".attn_v."));
    const bool out=il<5 && strstr(t->name,".attn_output.");
    if(!ffn && !kv && !out && strcmp(t->name,"fc.weight"))return 0;
    GGML_ASSERT(m==1 || m==2);
    return m;
}
static size_t packed_bytes(const ggml_tensor *t,int m){
    if(m==8)return size_t(t->ne[0]/256)*size_t(t->ne[1])*134;
    if(m>=3)return ggml_nbytes(t);
    size_t nt=size_t(t->ne[0]/256)*size_t(t->ne[1]/16);
    return m==1?2144*nt:(2032*nt+16384+64);
}
void upload(const void *src,void *dst,int K,int M,int kind,size_t capacity,const char *name);
bool gated(ggml_backend_cuda_context &ctx,const ggml_tensor *glu,ggml_tensor *y,int kind);
bool packed_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                   ggml_tensor * output, int gate_kind, int up_kind);
bool run_gate_up(ggml_backend_cuda_context &ctx,ggml_tensor * first,ggml_tensor * second,int kind,int other_kind,int which);
bool attention_gate(ggml_backend_cuda_context &ctx,const ggml_tensor * sig,const ggml_tensor * mul,ggml_tensor * dst,int kind);
void run(ggml_backend_cuda_context &ctx,const ggml_tensor*w,const ggml_tensor*x,ggml_tensor*y,int kind);
}
