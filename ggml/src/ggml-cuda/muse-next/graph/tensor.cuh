#pragma once
#include "../native/native.cuh"
#include "../tensor/iq2_tensor.cuh"
#include "../tune/profile.hpp"

namespace muse_next_graph {
inline int tensor_mode() {
    static const int mode=[] {
        const char * env=std::getenv("MUSE_NEXT_TENSOR");
        return env && (env[0]=='1' || env[0]=='2') && !env[1] ? env[0]-'0' : 0;
    }();
    return mode;
}
inline bool selected_ffn(const ggml_tensor * w) {
    if (!w || w->type!=GGML_TYPE_IQ2_S || w->view_src || w->op!=GGML_OP_NONE ||
        w->ne[2]!=1 || w->ne[3]!=1 || w->ne[0]<256 || w->ne[0]>32768 ||
        w->ne[0]%256 || w->ne[1]<1 || w->ne[1]>32768 ||
        w->nb[0]!=82 || w->nb[1]!=size_t(w->ne[0]/256)*82 || !ggml_is_contiguous(w))
        return false;
    static const char * name=std::getenv("MUSE_NEXT_TENSOR_NAME");
    if ((name && *name && std::strcmp(w->name,name)) || std::strncmp(w->name,"blk.",4)) return false;
    const char * suffix=w->name+4;
    while (*suffix>='0' && *suffix<='9') ++suffix;
    return suffix!=w->name+4 && (!std::strcmp(suffix,".ffn_gate.weight") ||
           !std::strcmp(suffix,".ffn_up.weight") || !std::strcmp(suffix,".ffn_down.weight"));
}

// One small device codebook per canonical CUDA0 weight buffer. The native
// layout already embeds this table. No allocator or device query runs in
// the capture-time lookup.
struct tables {
    std::mutex lock;
    std::vector<std::pair<ggml_backend_buffer_t,uint64_t *>> by_buffer;
    uint64_t * get(ggml_backend_buffer_t owner) const {
        for (auto & item:by_buffer) if (item.first==owner) return item.second;
        return nullptr;
    }
};
inline tables & grids() { static tables * t=new tables; return *t; }
inline void report_tensor(int variant,bool native,bool tuned) {
    static std::atomic<unsigned> seen{0};
    const unsigned bit=1u<<(variant+(native?4:0)+(tuned?8:0));
    if ((seen.load(std::memory_order_relaxed)&bit) ||
        (seen.fetch_or(bit,std::memory_order_relaxed)&bit)) return;
    GGML_LOG_INFO("Muse IQ2 dispatch layout=%s kernel=%s variant=%d tuned=%d\n",
        native?"native":"canonical",variant?"wmma":"scalar",variant,int(tuned));
}
inline bool try_tensor(ggml_backend_cuda_context & ctx,const ggml_tensor * w,
                       const ggml_tensor * x,ggml_tensor * y,bool native) {
    if ((!native && tensor_mode()!=1) || !selected_ffn(w) ||
        ggml_cuda_info().devices[ctx.device].cc<860) return false;
    muse_iq2_tensor::Args a{};
    if (native) {
        if (!muse_native::view_for(w,a.packed,a.grid)) return false;
    } else {
        if (w->extra || muse_hook::mode(w)) return false;
        auto & t=grids();
        std::lock_guard<std::mutex> guard(t.lock);
        a.grid=t.get(w->buffer);
        if (!a.grid) return false;
        a.canonical=static_cast<const uint8_t *>(w->data);
    }
    a.input=static_cast<const float *>(x->data);
    a.output=static_cast<float *>(y->data);
    a.rows=int(w->ne[1]); a.columns=int(w->ne[0]); a.tokens=int(x->ne[1]);
    a.input_stride=x->nb[1]/4; a.output_stride=y->nb[1]/4;
    const int tuned=muse_tune::selected_variant(ctx.device,a.rows,a.columns,a.tokens,native);
    a.variant=tuned ? tuned : (a.tokens<=4 ? 1 : 2);
    if (!muse_iq2_tensor::supports(a)) return false;
    CUDA_CHECK(muse_iq2_tensor::launch(a,ctx.stream()));
    report_tensor(a.variant,native,tuned!=0);
    return true;
}
} // namespace muse_next_graph

bool muse_next_has_native_plan() {
    return !muse_native::plan().empty();
}
bool muse_next_canonical_iq2(const ggml_tensor * t,int device) {
    return device==0 && muse_next_graph::tensor_mode()==1 && muse_next_graph::selected_ffn(t);
}
void muse_next_prepare_tensor_core(const ggml_tensor * t) {
    using namespace muse_next_graph;
    if (!tensor_mode() || !selected_ffn(t) || !t->buffer) return;
    muse_tune::prime(0);
    if (tensor_mode()!=1 || t->extra || muse_native::live(t)) return;
    int device=-1;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device!=0 || ggml_cuda_info().devices[0].cc<860) return;
    auto & storage=grids();
    std::lock_guard<std::mutex> guard(storage.lock);
    if (storage.get(t->buffer)) return;
    const static auto grid=muse_native::codebook();
    uint64_t * ptr=nullptr;
    auto rc=cudaMalloc(reinterpret_cast<void **>(&ptr),sizeof(grid));
    if (rc==cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return;
    }
    CUDA_CHECK(rc);
    CUDA_CHECK(cudaMemcpy(ptr,grid.data(),sizeof(grid),cudaMemcpyHostToDevice));
    storage.by_buffer.emplace_back(t->buffer,ptr);
}
void muse_next_tensor_release(ggml_backend_buffer_t buffer) {
    using namespace muse_next_graph;
    if (tensor_mode()!=1) return;
    auto & storage=grids();
    std::lock_guard<std::mutex> guard(storage.lock);
    auto & entries=storage.by_buffer;
    for (auto it=entries.begin();it!=entries.end();++it) {
        if (it->first!=buffer) continue;
        int device=-1;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaFree(it->second));
        CUDA_CHECK(cudaSetDevice(device));
        entries.erase(it);
        break;
    }
}
