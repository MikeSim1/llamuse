#pragma once
#include "interface.cuh"
#include "plan.hpp"
#include "../packing/iq2_pack.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <cstdlib>
#include <fstream>

namespace muse_native {
inline const std::vector<entry> & plan() {
    static const auto entries=[] {
        const char * file=std::getenv("MUSE_NEXT_IQ2_PLAN");
        if (!file || !*file) return std::vector<entry>{};
        try {
            std::ifstream input(file);
            return read_plan(input);
        } catch (const std::exception & error) {
            GGML_ABORT("invalid MUSE_NEXT_IQ2_PLAN: %s",error.what());
        }
        return std::vector<entry>{};
    }();
    return entries;
}
inline const entry * selected(const ggml_tensor * t,int device) {
    if (!t || device!=0 || t->type!=GGML_TYPE_IQ2_S || t->op!=GGML_OP_NONE || t->view_src ||
        t->ne[2]!=1 || t->ne[3]!=1 || !ggml_is_contiguous(t) ||
        ggml_type_size(GGML_TYPE_IQ2_S)!=82 || ggml_blck_size(GGML_TYPE_IQ2_S)!=256) return nullptr;
    for (auto & e : plan())
        if (e.name==t->name && t->ne[0]==e.columns && t->ne[1]==e.rows &&
            ggml_nbytes(t)==e.canonical_bytes()) return &e;
    return nullptr;
}
inline const entry * attached(const ggml_tensor * t) {
    if (!t || t->type!=GGML_TYPE_IQ2_S || !t->extra) return nullptr;
    const auto & entries=plan();
    if (entries.empty()) return nullptr;
    const auto first=reinterpret_cast<std::uintptr_t>(entries.data());
    const auto marker=reinterpret_cast<std::uintptr_t>(t->extra);
    if (marker<first) return nullptr;
    const auto offset=marker-first;
    return offset%sizeof(entry)==0 && offset/sizeof(entry)<entries.size() ?
        &entries[offset/sizeof(entry)] : nullptr;
}

std::size_t allocation_bytes(const ggml_tensor * t,int device) {
    if (auto * e=selected(t,device)) return e->stored_bytes();
    return 0;
}
bool mark(ggml_tensor * t,int device) {
    if (auto * e=selected(t,device)) {
        t->extra=const_cast<entry *>(e);
        return true;
    }
    return false;
}
bool live(const ggml_tensor * t) { return attached(t)!=nullptr; }

inline std::array<uint64_t,1024> codebook() {
    std::array<uint64_t,1024> grid{};
    const auto * traits=ggml_get_type_traits(GGML_TYPE_IQ2_S);
    if (!traits || !traits->to_float) GGML_ABORT("GGML IQ2_S CPU decoder is missing");
    alignas(16) uint8_t raw[82]{};
    raw[1]=0x3c;
    float values[256]{};
    for (unsigned code=0;code<grid.size();++code) {
        raw[2]=uint8_t(code);
        raw[66]=uint8_t(code>>8);
        traits->to_float(raw,values,256);
        for (unsigned lane=0;lane<8;++lane) {
            const float value=8.f*values[lane];
            if (!(value>=0 && value<=255 && std::floor(value)==value))
                GGML_ABORT("GGML IQ2_S decoder disagrees with its codebook geometry");
            grid[code]|=uint64_t(value)<<(8*lane);
        }
    }
    return grid;
}

bool upload(const ggml_tensor * t,const void * src,std::size_t offset,std::size_t count) {
    const auto * e=attached(t);
    if (!e) return false;
    if (!src || !t->data || t->view_src || offset || count!=e->canonical_bytes())
        GGML_ABORT("native IQ2_S requires a complete upload for %s",t->name);
    const auto * raw=static_cast<const uint8_t *>(src);
    if (checksum(raw,count)!=e->hash) GGML_ABORT("native IQ2_S plan does not match %s",t->name);
    try {
        const auto packed=muse_iq2_pack::pack(raw,count,e->rows,e->blocks(),0.);
        if (!packed || !matches(*e,*packed)) GGML_ABORT("native IQ2_S allocation changed for %s",t->name);
        const auto canonical=muse_iq2_pack::unpack(*packed);
        if (canonical.size()!=count || std::memcmp(raw,canonical.data(),count))
            GGML_ABORT("native IQ2_S round trip failed for %s",t->name);
        static const auto grid=codebook();
        auto * dst=static_cast<uint8_t *>(t->data);
        CUDA_CHECK(cudaMemcpy(dst,grid.data(),grid_bytes,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst+grid_bytes,packed->offsets.data(),4*e->offsets_words(),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst+grid_bytes+4*e->offsets_words(),packed->payload.data(),
                              4*e->payload_words,cudaMemcpyHostToDevice));
    } catch (const std::exception & error) {
        GGML_ABORT("native IQ2_S upload of %s failed: %s",t->name,error.what());
    }
    return true;
}

bool view_for(const ggml_tensor * t,muse_iq2_pack::DeviceView & view,const uint64_t * & grid) {
    const auto * e=attached(t);
    if (!e || !t->data || t->view_src || t->ne[0]!=e->columns || t->ne[1]!=e->rows) return false;
    const auto * data=static_cast<const uint8_t *>(t->data);
    grid=reinterpret_cast<const uint64_t *>(data);
    const auto * offsets=reinterpret_cast<const uint32_t *>(data+grid_bytes);
    view={offsets,offsets+e->offsets_words(),e->layout,e->rows,e->blocks(),e->tiles()};
    return true;
}

bool download(const ggml_tensor * t,void * dst,std::size_t offset,std::size_t count) {
    const auto * e=attached(t);
    if (!e) return false;
    if (!dst || !t->data || t->view_src || offset>e->canonical_bytes() || count>e->canonical_bytes()-offset)
        GGML_ABORT("invalid native IQ2_S read of %s",t->name);
    int previous=-1;
    CUDA_CHECK(cudaGetDevice(&previous));
    CUDA_CHECK(cudaSetDevice(0));
    try {
        muse_iq2_pack::PackedMatrix matrix{e->layout,e->rows,e->blocks(),e->tiles(),{},{}};
        matrix.offsets.resize(e->offsets_words());
        matrix.payload.resize(e->payload_words);
        const auto * ptr=static_cast<const uint8_t *>(t->data)+grid_bytes;
        CUDA_CHECK(cudaMemcpy(matrix.offsets.data(),ptr,4*e->offsets_words(),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(matrix.payload.data(),ptr+4*e->offsets_words(),4*e->payload_words,cudaMemcpyDeviceToHost));
        // Device data originates exclusively from a validated whole upload.
        const auto canonical=muse_iq2_pack::unpack(matrix);
        if (checksum(canonical.data(),canonical.size())!=e->hash)
            GGML_ABORT("native IQ2_S data readback failed for %s",t->name);
        std::memcpy(dst,canonical.data()+offset,count);
    } catch (const std::exception & error) {
        GGML_ABORT("native IQ2_S download of %s failed: %s",t->name,error.what());
    }
    CUDA_CHECK(cudaSetDevice(previous));
    return true;
}

static __global__ void convert_bf16(const __nv_bfloat16 * input,float * output,
                                    std::size_t pitch,int columns,int width) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned token=blockIdx.y;
    if (i<unsigned(columns) && token<unsigned(width))
        output[token*columns+i]=__bfloat162float(input[token*pitch+i]);
}

template<unsigned Width>
inline void project(muse_iq2_pack::DeviceView view,const uint64_t * grid,const float * x,
                    std::size_t xp,float * y,std::size_t yp,cudaStream_t stream) {
    CUDA_CHECK(muse_iq2_pack::launch_projection<Width>(
        view,x,xp,y,yp,muse_iq2_pack::IQ2SDequantizer{grid},stream));
}

void run(ggml_backend_cuda_context & ctx,const ggml_tensor * w,const ggml_tensor * x,ggml_tensor * y) {
    muse_iq2_pack::DeviceView view{};
    const uint64_t * grid=nullptr;
    if (!view_for(w,view,grid) || ctx.device!=0 || !x || !y || !x->data || !y->data ||
        (x->type!=GGML_TYPE_F32 && x->type!=GGML_TYPE_BF16) || y->type!=GGML_TYPE_F32 ||
        x->ne[0]!=w->ne[0] || y->ne[0]!=w->ne[1] || x->ne[1]!=y->ne[1] ||
        x->ne[1]<1 || x->ne[2]!=1 || y->ne[2]!=1 || x->ne[3]!=1 || y->ne[3]!=1 ||
        x->nb[0]!=ggml_element_size(x) || y->nb[0]!=4 || x->nb[1]%x->nb[0] ||
        y->nb[1]%4 || x->nb[1]/x->nb[0]<std::size_t(x->ne[0]) ||
        y->nb[1]/4<std::size_t(y->ne[0]))
        GGML_ABORT("unsupported matmul with native IQ2_S allocation for %s",w->name);
    const int columns=int(x->ne[0]);
    const auto stream=ctx.stream();
    const bool bf16=x->type==GGML_TYPE_BF16;
    // Reserve one reusable eight-token conversion tile. The two operations
    // use the same stream, so reuse stays ordered during eager and replay.
    ggml_cuda_pool_alloc<float> scratch(ctx.pool());
    if (bf16) scratch.alloc(8*columns);
    for (int64_t cursor=0;cursor<x->ne[1];cursor+=8) {
        const int n=int(std::min<int64_t>(8,x->ne[1]-cursor));
        const auto * src=static_cast<const uint8_t *>(x->data)+cursor*x->nb[1];
        const auto * input=reinterpret_cast<const float *>(src);
        std::size_t stride=x->nb[1]/4;
        if (bf16) {
            convert_bf16<<<dim3((columns+255)/256,n),256,0,stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(src),scratch.get(),x->nb[1]/2,columns,n);
            CUDA_CHECK(cudaPeekAtLastError());
            input=scratch.get();
            stride=columns;
        }
        auto * out=static_cast<float *>(y->data)+cursor*(y->nb[1]/4);
        switch (n) {
            case 1: project<1>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            case 2: project<2>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            case 3: project<3>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            case 4: project<4>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            case 5: project<5>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            case 6: project<6>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            case 7: project<7>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            case 8: project<8>(view,grid,input,stride,out,y->nb[1]/4,stream); break;
            default: GGML_ABORT("invalid native IQ2_S batch");
        }
    }
}
}
