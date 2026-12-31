#pragma once

// Included only by fattn.cu, after the generic kernels have been defined.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "../muse-38i-mask.h"
#include "internal-ops.cuh"
#include "muse-38kn-attn-workspace.cuh"
#include "muse-kv-pack.cuh"
#include "muse-observe.cuh"
#include <cstdlib>

template<> __host__ __device__ inline auto ggml_cuda_fattn_kv_dtype<GGML_TYPE_Q4_0>() { return muse_kv_block<16>{}; }
template<> __host__ __device__ inline auto ggml_cuda_fattn_kv_dtype<GGML_TYPE_Q8_0>() { return muse_kv_block<32>{}; }

// Preserve mask, reductions, stream-K and output arithmetic from the existing
// MMA implementation. Decode directly into shared memory instead of reserving
// a half-precision copy of the entire prefix for each attention invocation.
template<int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async,
         bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, int bytes>
struct flash_attn_load_tile_impl<warp_size,nwarps,I,J,stride_tile,use_cp_async,oob_check,
        use_sparse,KV_indirection,use_swizzle,muse_kv_block<bytes>,half2> {
    static __device__ __forceinline__ void load(
            const muse_kv_block<bytes> * __restrict__ KV, half2 * __restrict__ tile_KV,
            const int D2, const int stride_KV, const int k_VKQ_0, const int i_sup,
            const int32_t * __restrict__ indices) {
        static_assert(warp_size == 32 && J == 128 && stride_tile % 4 == 0);
        GGML_UNUSED(D2);
        const int part = threadIdx.x & 15;
        const int k = part*4;
        // As with the non-async FP16 loader, each store is complete before
        // the shared tile's consumer barrier. Mask copies may still be async.
#pragma unroll
        for (int base=0; base<I; base+=2*nwarps) {
            const int i = base + 2*threadIdx.y + (threadIdx.x >> 4);
            if (i >= I) break;
            int row = k_VKQ_0 + i;
            if constexpr (use_sparse) {
                row = i < i_sup ? indices[row] : -1;
            } else if (oob_check && i >= i_sup) {
                row = -1;
            } else if constexpr (KV_indirection) {
                if (indices) row = max(indices[row],0);
            }
            uint4 vals = make_uint4(0,0,0,0);
            if (row >= 0) {
                vals = muse_kv_expand8(KV[int64_t(row)*stride_KV+(part>>2)],part & 3);
            }
            half2 * dst = tile_KV + i*stride_tile + k;
            if constexpr (use_swizzle) dst = ggml_cuda_mma::swizzle<stride_tile>(tile_KV,i*stride_tile+k,i);
            *reinterpret_cast<uint4 *>(dst) = vals;
        }
    }
};

static int muse_kv_direct_mode() {
    static const int mode = [] {
        const char * s = std::getenv("MUSE_KV_DIRECT");
        return s ? std::atoi(s) : 0;
    }();
    return mode;
}

static bool muse_kv_direct_eligible(int device, const ggml_tensor * op) {
    const int mode=muse_kv_direct_mode();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (mode<1 || (mode>7 && mode!=10) || cc != GGML_CUDA_CC_AMPERE_GA10X) return false;
    const auto * q=op->src[0], * k=op->src[1], * v=op->src[2], * mask=op->src[3];
    const bool compact_tree = op->op_params[10] == muse38j::tree_mask_flag;
    if ((!compact_tree && (!mask || mask->type!=GGML_TYPE_F16)) || op->src[4] || op->src[6] || op->src[7] ||
        q->type!=GGML_TYPE_F32 || q->ne[0]!=128 || q->ne[2]!=32 || q->ne[3]!=1 ||
        k->ne[0]!=128 || v->ne[0]!=128 || k->ne[2]!=2 || v->ne[2]!=2 ||
        k->ne[3]!=1 || v->ne[3]!=1 || k->type!=v->type ||
        (k->type!=GGML_TYPE_Q4_0 && k->type!=GGML_TYPE_Q8_0) ||
        k->ne[1]!=v->ne[1] || k->ne[1]<4096 || k->ne[1]>1048576 ||
        k->ne[1]%FATTN_KQ_STRIDE!=0 || (mask && mask->ne[0]!=k->ne[1]) ||
        (mode==2 && q->ne[1]>8) || (mode==3 && q->ne[1]<=8) ||
        (mode==5 && k->ne[1]<=131072) || ((mode==6 || mode==7 || mode==10) && k->ne[1]<=65536)) return false;
    if (mode>=4 && (!ggml_is_contiguous(op) || op->type!=GGML_TYPE_F32 ||
        op->ne[0]!=128 || op->ne[1]!=32 || op->ne[2]!=q->ne[1] ||
        op->ne[3]!=1 || ggml_cuda_info().devices[device].nsm%2)) return false;
    if (op->src[5] && !(ggml_cuda_fattn_is_muse_tree(op) && ggml_cuda_fattn_muse_tree_layout(op))) return false;
    const size_t ts = ggml_type_size(k->type);
    for (int j=0;j<4;j++) if (k->nb[j]%ts || v->nb[j]%ts) return false;
    if (ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc,op)!=8) return false;
    const int ncols1=q->ne[1]<=1 ? 1 : q->ne[1]<=2 ? 2 : q->ne[1]<=4 ? 4 : 8;
    return ggml_cuda_fattn_mma_get_nbatch_K2(128,128,ncols1*8,cc)==64 &&
           ggml_cuda_fattn_mma_get_nbatch_V2(128,128,ncols1*8,cc)==64 &&
           !ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc,op,ncols1,8) &&
           !ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc,op,1,8);
}

// For interleaved heads, a single copy of the entire active prefix avoids
// reading the same cache lines twice on the host link. Keep the allocation
// decision independent of pointers, which may be unset during graph sizing.
static bool muse_kv_both(const ggml_tensor * dst) {
    const auto * k=dst->src[1], * v=dst->src[2];
    const size_t row=ggml_row_size(k->type,128);
    return k->ne[1]<=147456 &&
        k->nb[2]==row && v->nb[2]==row && k->nb[1]==2*row && v->nb[1]==2*row;
}

static size_t muse_kv_space(const ggml_tensor * dst) {
    // Dense fallback reads directly from the backing store. Its workspace
    // holds one bounded slice of the reconstructed causal mask.
    if (dst->op_params[10] & muse38i::compact_mask_flag) return 0;
    const int64_t mask=2*dst->src[1]->ne[1]*dst->src[0]->ne[1];
    // Keep the 64 MiB transfer strip for every verification batch and
    // small/medium prompts. At full width a 32-query FP16 mask is 64 MiB
    // on its own. Bound the two allocations together to 96 MiB.
    static const bool trim = std::getenv("MUSE_IQ2_1M") && std::getenv("MUSE_1M_TILE") &&
            std::atoi(std::getenv("MUSE_1M_TILE"))==32;
    if (trim && mask>(32LL<<20) && mask<=(64LL<<20)) return 32u<<20;
    return mask<=64*1024*1024 ? 64u<<20 : mask<=96*1024*1024 ? 32u<<20 : mask<=112*1024*1024 ? 16u<<20 : 0;
}

static bool muse_kv_async_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("MUSE_LC_ASYNC");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled && !muse_lc_reference;
}

static bool muse_kv_is_mapped(const ggml_tensor * tensor) {
    const auto * storage = tensor->view_src ? tensor->view_src : tensor;
    return storage->buffer && std::strcmp(ggml_backend_buffer_name(storage->buffer), "CUDA0_Mapped_KV") == 0;
}

template<int bytes>
struct ggml_fattn_kv_passes<muse_kv_block<bytes>> {
    static constexpr bool enabled = true;
    static constexpr int row_bytes=8*sizeof(muse_kv_block<bytes>);
    static constexpr size_t state_bytes=8u<<20;
    static constexpr int max_words=144;
    static ggml_fattn_kv_pass plan_for_buffers(ggml_tensor * dst,int grid,int tiles,int tile_rows,int threads,int buffers) {
        ggml_fattn_kv_pass p;
        if (muse_kv_direct_mode()!=10 || dst->src[1]->ne[1]<=147456 ||
            dst->src[0]->ne[1]>64 || grid%2 || size_t(grid)*threads*max_words*4>state_bytes) return p;
        for (const auto * t:{dst->src[1],dst->src[2]}) {
            if (t->nb[1]!=row_bytes || t->nb[2]!=row_bytes/2 || t->ne[2]!=2 || t->ne[1]%tile_rows) return p;
        }
        const int n=dst->src[1]->ne[1], parts=grid/tiles;
        const size_t budget=muse_kv_space(dst);
        if (budget<=state_bytes) return p;
        char * state = muse38kn_scratch::region(dst, budget);
        if (!state) return p;
        const size_t room=(budget-state_bytes)/buffers;
        if (grid%tiles) {
            const int segments=grid<tiles ? 3 : 2;
            if (grid*2<tiles || size_t(segments)*grid*threads*max_words*4>state_bytes) return p;
            const int rows=int(room/(2*row_bytes*tile_rows))*tile_rows;
            if (rows<tile_rows) return p;
            // A tile starts at the first block that covers it. Multi-stage
            // kernels rotate by the distance to that block's leading edge.
            const int64_t work=int64_t(n/tile_rows)*tiles;
            int tail=0;
            for (int i=1;i<tiles;++i) {
                const int64_t first=int64_t(i)*(n/tile_rows);
                const int64_t block=((first+1)*grid-1)/work;
                const int rotation=int(first-block*work/grid)%(n/tile_rows);
                tail=std::max(tail,rotation*tile_rows);
            }
            p.rows=rows;
            p.state=state;
            p.parts=grid<tiles ? -2 : -1;
            p.count=(n+rows-1)/rows+(tail+rows-1)/rows;
            p.buffers=buffers;
            return p;
        }
        const int span=room/(2*row_bytes*parts*tile_rows);
        // One extra tile in a longer partition must still fit the final pass.
        if (span<2) return p;
        const int total=n/tile_rows;
        const int count=(total/parts+span-2)/(span-1);
        const int width=(total/parts+count-1)/count;
        if (count<1 || (count-1)*width>=total/parts || (total+parts-1)/parts-(count-1)*width>width) {
            // The final interval is potentially one tile longer. Increase
            // the uniform width only if all last intervals are nonempty.
            const int larger=width+1;
            if ((count-1)*larger>=total/parts || larger>span) return p;
            p.rows=larger*tile_rows;
        } else {
            p.rows=width*tile_rows;
        }
        p.state=state;
        p.parts=parts;
        p.count=count;
        p.buffers=buffers;
        GGML_ASSERT(state_bytes+size_t(2)*buffers*parts*p.rows*row_bytes<=budget);
        return p;
    }
    static ggml_fattn_kv_pass plan(ggml_tensor * dst,int grid,int tiles,int tile_rows,int threads,cudaStream_t stream) {
        if (muse_kv_async_enabled() && muse_kv_is_mapped(dst->src[1]) && muse_kv_is_mapped(dst->src[2])) {
            cudaStreamCaptureStatus status;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
            if (status == cudaStreamCaptureStatusNone) {
                auto pass = plan_for_buffers(dst,grid,tiles,tile_rows,threads,2);
                if (pass.count > 1) {
                    return pass;
                }
            }
        }
        return plan_for_buffers(dst,grid,tiles,tile_rows,threads,1);
    }
    static ggml_fattn_kv_pipeline pipeline(ggml_backend_cuda_context & ctx) {
        auto & resources = *ctx.internal_async;
        if (!resources.muse_kv_stream) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&resources.muse_kv_stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&resources.muse_kv_ready, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&resources.muse_kv_consumed, cudaEventDisableTiming));
        }
        return {resources.muse_kv_stream, resources.muse_kv_ready, resources.muse_kv_consumed};
    }
    static void note(const ggml_tensor * dst,const ggml_fattn_kv_pass & p,int grid,int tiles,
                     bool stream_k,bool indexed,bool prefix_share) {
        static const bool diagnostics = std::getenv("MUSE_LC_ASYNC_DIAG") != nullptr;
        if ((!diagnostics && p.buffers != 2) || dst->src[1]->ne[1] <= 147456) {
            return;
        }
        const int64_t nq = dst->src[0]->ne[1];
        const int64_t nkv = dst->src[1]->ne[1];
        const int qb = nq <= 8 ? 0 : nq <= 16 ? 1 : nq <= 32 ? 2 : 3;
        const int kb = nkv <= 262144 ? 0 : nkv <= 524288 ? 1 : 2;
        const int slot = (kb*4 + qb)*4 + 2*int(indexed) + int(p.buffers == 2);
        static thread_local uint64_t reported = 0;
        if (reported & (1ull << slot)) {
            return;
        }
        reported |= 1ull << slot;
        GGML_LOG_INFO("Muse KV staging: nq=%lld nkv=%lld stream_k=%d indexed=%d shared=%d grid=%d tiles=%d parts=%d passes=%d rows=%d buffers=%d\n",
            (long long)nq, (long long)nkv, stream_k, indexed, prefix_share, grid, tiles, p.parts, p.count, p.rows, p.buffers);
    }
    static void copy(const ggml_tensor * dst,ggml_fattn_kv_pass p,int tile_rows,cudaStream_t stream) {
        const int tiles=dst->src[1]->ne[1]/tile_rows;
        const size_t strip_bytes = size_t(std::max(1, p.parts))*p.rows*row_bytes;
        char * target = p.state + state_bytes + 2*p.buffer*strip_bytes;
        for (const auto * t:{dst->src[1],dst->src[2]}) {
            if (p.parts<0) {
                const int sweep=(tiles*tile_rows+p.rows-1)/p.rows;
                const int first=(p.index%sweep)*p.rows;
                const int count=std::min(p.rows,tiles*tile_rows-first);
                muse_lc_copy(t, target, first, count, stream);
                target+=size_t(p.rows)*row_bytes;
                continue;
            }
            for (int part=0;part<p.parts;++part) {
                const int first=part*tiles/p.parts*tile_rows + p.index*p.rows;
                const int stop=std::min(first+p.rows,(part+1)*tiles/p.parts*tile_rows);
                GGML_ASSERT(stop>first && (p.index+1==p.count || stop-first==p.rows));
                muse_lc_copy(t, target, first, stop-first, stream);
                target+=size_t(p.rows)*row_bytes;
            }
        }
        if (muse_observe::active) {
            const char * keys = p.state + state_bytes + 2*p.buffer*strip_bytes;
            muse_observe::stage(dst->src[1], {keys, p.parts, p.index, p.rows, tile_rows}, p.count, stream);
        }
    }
};

// Alternative to decoding packed rows inside every MMA tile. Expand one of
// the two independent KV heads exactly once per invocation. Both half-head
// passes reuse a single scratch region and the ordinary pipelined MMA kernel.
static size_t muse_kv_extra(const ggml_tensor * dst) {
    // A 1M slot cannot afford an unpacked device copy of all keys and
    // values. For medium histories, read each packed head from PCIe once.
    // Scratch for a 262144 x 128 Q8_0 K/V head pair is 68 MiB.
    if (muse_kv_direct_mode()==10) {
        const auto * k=dst->src[1];
        if (k->ne[1]>147456) return muse_kv_space(dst);
        return muse_kv_both(dst) ? 4*size_t(k->ne[1])*ggml_row_size(k->type,128) : 0;
    }
    if (muse_kv_direct_mode()==7) {
        auto * k=dst->src[1];
        return k->ne[1]>262144 ? 0 :
            ggml_nbytes(dst)/2 + 2*size_t(k->ne[1])*ggml_row_size(k->type,128);
    }
    return muse_kv_direct_mode()<4 ? 0 :
        ggml_nbytes(dst)/2 + size_t(dst->src[1]->ne[1])*128*2*sizeof(half);
}

template<int bytes>
static __global__ void muse_kv_stage_head(
        const muse_kv_block<bytes> * __restrict__ k, const muse_kv_block<bytes> * __restrict__ v,
        int sk, int sv, uint4 * __restrict__ dest, int n) {
    const int idx = blockIdx.x*blockDim.x+threadIdx.x;
    const int row = idx/16;
    const int part = idx%16;
    const auto * src = blockIdx.y ? v : k;
    const int stride = blockIdx.y ? sv : sk;
    dest[blockIdx.y*n*16+idx] = muse_kv_expand8(src[int64_t(row)*stride+part/4],part%4);
}

static __global__ void muse_kv_scatter_head(const uint4 * __restrict__ src, uint4 * __restrict__ dst, int head) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int width=16*128*sizeof(float)/sizeof(uint4);
    dst[width*(2*(i/width)+head)+i%width]=src[i];
}

template<int bytes,typename word>
static __global__ void muse_kv_pack_head(const word * __restrict__ k,
        const word * __restrict__ v,int sk,int sv,word * __restrict__ dst,int n) {
    constexpr int words=4*sizeof(muse_kv_block<bytes>)/sizeof(word);
    static_assert(!((4*sizeof(muse_kv_block<bytes>))%sizeof(word)));
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=i/words;
    const auto * src=blockIdx.y ? v : k;
    const int stride=blockIdx.y ? sv : sk;
    dst[blockIdx.y*n*words+i]=src[int64_t(row)*stride+i%words];
}

template<int bytes,bool packed=false>
static void muse_kv_heads(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto q=*dst->src[0], k=*dst->src[1], v=*dst->src[2], y=*dst;
    const int n=int(k.ne[1]);
    const size_t out=ggml_nbytes(dst);
    y.data=(char *)dst->data+out;
    y.ne[1]=16;
    y.nb[2]/=2;
    y.nb[3]/=2;
    y.src[0]=&q; y.src[1]=&k; y.src[2]=&v;
    y.op_params[11]=0x4d484456;
    q.ne[2]=16;
    q.nb[3]/=2;
    k.data=(char *)y.data+out/2;
    using block=muse_kv_block<bytes>;
    constexpr size_t pitch=packed ? 4*sizeof(block) : 128*sizeof(half);
    v.data=(char *)k.data+size_t(n)*pitch;
    for (auto * t:{&k,&v}) {
        if constexpr (!packed) t->type=GGML_TYPE_F16;
        t->ne[2]=1;
        t->nb[0]=packed ? sizeof(block) : sizeof(half);
        t->nb[1]=pitch;
        t->nb[2]=t->nb[3]=size_t(n)*t->nb[1];
        t->view_src=nullptr;
        t->view_offs=0;
    }
    GGML_ASSERT(ggml_nbytes(&y)==out/2 && ggml_cuda_fattn_muse_head_view(&y));
    GGML_ASSERT(size_t((char *)v.data-(char *)y.data)+size_t(n)*pitch==muse_kv_extra(dst));
    for(int head=0;head<2;++head) {
        q.data=(char *)dst->src[0]->data+size_t(head)*16*q.nb[2];
        auto * a=dst->src[1], * b=dst->src[2];
        if constexpr (packed) {
            static_assert(pitch%sizeof(uint16_t)==0);
            GGML_ASSERT(n%256==0);
            const auto * start_k=(const char *)a->data+head*a->nb[2];
            const auto * start_v=(const char *)b->data+head*b->nb[2];
            if (muse_kv_direct_mode()>=8 && (uintptr_t(start_k)|uintptr_t(start_v)|a->nb[1]|b->nb[1]|uintptr_t(k.data))%8==0) {
                muse_kv_pack_head<bytes><<<dim3(n/256*(pitch/8),2),256,0,ctx.stream()>>>(
                    (const uint2 *)start_k,(const uint2 *)start_v,
                    int(a->nb[1]/8),int(b->nb[1]/8),(uint2 *)k.data,n);
            } else {
                muse_kv_pack_head<bytes><<<dim3(n/256*(pitch/2),2),256,0,ctx.stream()>>>(
                    (const uint16_t *)start_k,(const uint16_t *)start_v,
                    int(a->nb[1]/2),int(b->nb[1]/2),(uint16_t *)k.data,n);
            }
            CUDA_CHECK(cudaGetLastError());
            constexpr auto quant=bytes==16 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,quant,quant>(ctx,&y);
        } else {
            muse_kv_stage_head<bytes><<<dim3(n/16,2),256,0,ctx.stream()>>>(
                (const block *)((const char *)a->data+head*a->nb[2]),
                (const block *)((const char *)b->data+head*b->nb[2]),
                int(a->nb[1]/sizeof(block)),int(b->nb[1]/sizeof(block)),(uint4 *)k.data,n);
            CUDA_CHECK(cudaGetLastError());
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_F16,GGML_TYPE_F16>(ctx,&y);
        }
        muse_kv_scatter_head<<<int(out/2/sizeof(uint4)/256),256,0,ctx.stream()>>>(
            (const uint4 *)y.data,(uint4 *)dst->data,head);
        CUDA_CHECK(cudaGetLastError());
    }
}

static void muse_kv_copy_both(ggml_backend_cuda_context & ctx,ggml_tensor * dst) {
    auto y=*dst, k=*dst->src[1], v=*dst->src[2];
    const size_t bytes=size_t(k.ne[1])*k.nb[1];
    GGML_ASSERT(bytes==ggml_nbytes(&k) && bytes==ggml_nbytes(&v) && 2*bytes==muse_kv_extra(dst));
    char * dest = muse38kn_scratch::region(dst, 2*bytes);
    GGML_ASSERT(dest);
    for (auto * t:{&k,&v}) {
        muse_lc_copy(t, dest, 0, int(t->ne[1]), ctx.stream());
        t->data=dest;
        t->view_src=nullptr;
        t->view_offs=0;
        dest+=bytes;
    }
    y.src[1]=&k;
    y.src[2]=&v;
    if (muse_observe::active) {
        muse_observe::stage(dst->src[1], {static_cast<const char *>(k.data), 1, 0, int(k.ne[1]), 256}, 1, ctx.stream());
    }
    if (k.type==GGML_TYPE_Q4_0) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_Q4_0,GGML_TYPE_Q4_0>(ctx,&y);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>(ctx,&y);
    }
}

static bool muse_38j_dense_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst, size_t prompt_bytes = 0);

static void muse_kv_direct(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static thread_local bool noted[2]={false,false};
    const bool prefill = dst->src[0]->ne[1]>8;
    if (!noted[prefill]) {
        GGML_LOG_INFO("Muse direct %s KV active on CUDA%d, mode=%d, nq=%lld, nkv=%lld\n",
            ggml_type_name(dst->src[1]->type),ctx.device,muse_kv_direct_mode(),
            (long long)dst->src[0]->ne[1],(long long)dst->src[1]->ne[1]);
        noted[prefill]=true;
    }
    const int mode=muse_kv_direct_mode();
    if (mode == 10 && (dst->ne[2] == 8 || dst->ne[2] == 16 ||
            (muse38kn::enabled(21) && dst->ne[2] <= muse38kn::question::wide &&
             dst->ne[2] % muse38kn::question::narrow_rows == 0)) && muse_38j_dense_verify(ctx, dst)) return;
    if (mode==10 && muse_kv_both(dst) && muse38kn_scratch::region(dst, muse_kv_extra(dst))) {
        muse_kv_copy_both(ctx,dst);
        return;
    }
    if (mode==7 && dst->src[1]->ne[1]<=262144) {
        if (dst->src[1]->type==GGML_TYPE_Q4_0) muse_kv_heads<16,true>(ctx,dst);
        else muse_kv_heads<32,true>(ctx,dst);
        return;
    }
    if (muse_kv_direct_mode()>=4 && muse_kv_direct_mode()<=6) {
        if (dst->src[1]->type==GGML_TYPE_Q4_0) muse_kv_heads<16>(ctx,dst);
        else muse_kv_heads<32>(ctx,dst);
        return;
    }
    if (dst->src[1]->type==GGML_TYPE_Q4_0) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_Q4_0,GGML_TYPE_Q4_0>(ctx,dst);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>(ctx,dst);
    }
}
#else
static bool muse_kv_direct_eligible(int, const ggml_tensor *) { return false; }
static size_t muse_kv_extra(const ggml_tensor *) { return 0; }
static void muse_kv_direct(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("Unsupported device"); }
#endif
