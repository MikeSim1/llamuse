#pragma once
#include "../packing/iq2_pack.cuh"
#include "../head/iq3s_head.cuh"
#include <memory>
#include <mutex>
#include <vector>
#include <cstring>
#include <cstdlib>

namespace muse_next_graph {
enum feature : unsigned { attention=1, gate=2, q4=4, packed=8, head=16, q8_gate=32 };
inline unsigned flags() {
    static const unsigned enabled = [] {
        const char * s = std::getenv("MUSE_NEXT_CUDA");
        if (!s || !*s) return 0u;
        char * end = nullptr;
        const auto mask = std::strtoul(s,&end,10);
        return !*end && mask <= 63 ? unsigned(mask) : 0u;
    }();
    return enabled;
}

// Obtain codebooks from the linked GGML version rather than from a possibly
// different quantizer checkout. d=1, the first group has scale nibble zero.
template<class Word, std::size_t N>
bool codebook(std::array<Word,N> & grid) {
    constexpr bool two = sizeof(Word)==8;
    static_assert((two && N==1024) || (sizeof(Word)==4 && N==512));
    const auto * traits = ggml_get_type_traits(two ? GGML_TYPE_IQ2_S : GGML_TYPE_IQ3_S);
    if (!traits || traits->blck_size != 256 || traits->type_size != (two ? 82 : 110) ||
        !traits->to_float) return false;
    alignas(16) uint8_t input[112]{};
    input[1] = 0x3c;
    float decoded[256]{};
    for (unsigned code=0; code<N; ++code) {
        input[2] = uint8_t(code);
        input[66] = uint8_t(code >> 8);
        traits->to_float(input,decoded,256);
        Word word = 0;
        for (unsigned lane=0; lane<sizeof(Word); ++lane) {
            const float value = decoded[lane] * (two ? 8.f : 1.f);
            if (!(value >= 0 && value <= 255 && std::floor(value)==value)) return false;
            word |= Word(value) << (lane*8);
        }
        grid[code] = word;
    }
    return true;
}

inline bool decode_reference(const uint8_t * row, float * out, int n) {
    const auto * traits = ggml_get_type_traits(GGML_TYPE_IQ3_S);
    if (!traits || !traits->to_float) return false;
    traits->to_float(row,out,n);
    return true;
}

struct resource {
    ggml_backend_buffer_t owner;
    const void * data;
    int64_t columns, rows;
    ggml_type type;
    int mode;
    void * storage = nullptr;
    muse_iq2_pack::DeviceView view{};
    const uint64_t * iq2_grid = nullptr;
    std::unique_ptr<muse_head::split_projection> split;
    explicit resource(const ggml_tensor * t) :
        owner(t->buffer), data(t->data), columns(t->ne[0]), rows(t->ne[1]),
        type(t->type), mode(muse_hook::mode(t)) {}
    resource(const resource &) = delete;
    ~resource() {
        split.reset();
        if (storage) {
            int old = 0;
            CUDA_CHECK(cudaGetDevice(&old));
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaFree(storage));
            CUDA_CHECK(cudaSetDevice(old));
        }
    }
    bool matches(const ggml_tensor * t) const {
        return owner==t->buffer && data==t->data && type==t->type && columns==t->ne[0] &&
               rows==t->ne[1] && mode==muse_hook::mode(t);
    }
    bool allocate(std::size_t size) {
        auto status = cudaMalloc(&storage,size);
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            return false;
        }
        CUDA_CHECK(status);
        return true;
    }
    bool pack_iq2(const uint8_t * bytes, std::size_t size) {
        auto matrix = muse_iq2_pack::pack(bytes,size,unsigned(rows),unsigned(columns/256));
        if (!matrix) return false;
        {
            const auto raw = muse_iq2_pack::unpack(*matrix);
            if (raw.size()!=size || std::memcmp(bytes,raw.data(),size)) return false;
        }
        std::array<uint64_t,1024> grid{};
        if (!codebook(grid)) return false;
        const auto a = matrix->offsets.size()*4, b = matrix->payload.size()*4;
        if (matrix->storage_bytes()+sizeof(grid) > size*0.95 || !allocate(sizeof(grid)+a+b)) return false;
        auto * offsets = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(storage)+sizeof(grid));
        auto * payload = offsets+matrix->offsets.size();
        CUDA_CHECK(cudaMemcpy(storage,grid.data(),sizeof(grid),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(offsets,matrix->offsets.data(),a,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(payload,matrix->payload.data(),b,cudaMemcpyHostToDevice));
        iq2_grid = static_cast<const uint64_t *>(storage);
        view = muse_iq2_pack::device_view(*matrix,offsets,payload);
        return true;
    }
    bool prepare_head(const uint8_t * bytes, std::size_t size) {
        using namespace muse_head;
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        if (count < 2 || (mode!=0 && mode!=3) || size != k_tensor_bytes) return false;
        std::array<uint32_t,k_grid_entries> grid{};
        if (!codebook(grid)) return false;
        if (!mode) {
            if (!allocate(sizeof(grid))) return false;
            CUDA_CHECK(cudaMemcpy(storage,grid.data(),sizeof(grid),cudaMemcpyHostToDevice));
        }
        split = std::make_unique<split_projection>();
        constexpr int tail = 16384;
        auto err = split->init(0,1,bytes,size,tail,k_max_batch,grid.data(),decode_reference,
            !std::getenv("MUSE_NEXT_PINNED"),split_projection::primary_weights::caller_owned);
        if (err!=cudaSuccess) {
            if (err==cudaErrorMemoryAllocation) (void)cudaGetLastError();
            GGML_LOG_WARN("Muse next split setup skipped (%s)\n",cudaGetErrorString(err));
            CUDA_CHECK(cudaSetDevice(0));
            return false;
        }
        const char * capture = std::getenv("MUSE_NEXT_HEAD_CAPTURE");
        if (capture && !std::strcmp(capture,"1")) {
            const cudaError_t capture_status = split->enable_capture();
            if (capture_status != cudaSuccess) {
                GGML_LOG_WARN("Muse next split capture unavailable (%s)\n",
                              cudaGetErrorString(capture_status));
            }
        }
        return true;
    }
};

struct registry {
    std::mutex mutex;
    std::vector<std::unique_ptr<resource>> weights;
    void erase(ggml_backend_buffer_t owner, const void * data) {
        weights.erase(std::remove_if(weights.begin(),weights.end(),[=](const auto & w) {
            return w->owner==owner && (!data || w->data==data);
        }),weights.end());
    }
};
inline registry & cache() {
    // CUDA resource lifetime is tied to buffer_free. Never call the runtime
    // from the DLL's process-detach destructor.
    static registry * instance = new registry;
    return *instance;
}

template<unsigned N>
cudaError_t packed_mm(const resource & r, const ggml_tensor * x, ggml_tensor * y, cudaStream_t stream) {
    return muse_iq2_pack::launch_projection<N>(r.view,static_cast<const float *>(x->data),x->nb[1]/4,
        static_cast<float *>(y->data),y->nb[1]/4,muse_iq2_pack::IQ2SDequantizer{r.iq2_grid},stream);
}

inline bool project(ggml_backend_cuda_context & ctx,const ggml_tensor * w,const ggml_tensor * x,
                    ggml_tensor * y,bool graph) {
    const int n = int(x->ne[1]);
    if (w->type == GGML_TYPE_IQ2_S) {
        if (!(flags()&packed) || n>8) return false;
    } else if (w->type == GGML_TYPE_IQ3_S) {
        if (!(flags()&head) || w->ne[1]!=muse_head::k_vocab_storage_rows ||
            !ggml_is_contiguous(x) || n>16) return false;
    } else return false;
    auto & state = cache();
    std::lock_guard<std::mutex> guard(state.mutex);
    for (auto & ptr : state.weights) {
        auto & r = *ptr;
        if (!r.matches(w)) continue;
        const auto stream = ctx.stream();
        if (r.split) {
            cudaStreamCaptureStatus capture;
            CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
            if (capture==cudaStreamCaptureStatusInvalidated ||
                ((graph || capture==cudaStreamCaptureStatusActive) && stream!=ctx.stream(ctx.device,0)) ||
                !r.split->supports_stream(stream,capture==cudaStreamCaptureStatusActive)) return false;
            const auto * input = static_cast<const float *>(x->data);
            auto * out = static_cast<float *>(y->data);
            const int first = r.split->leading_rows();
            const auto primary = [&](cudaStream_t s) -> cudaError_t {
                if (!r.mode) return muse_head::launch(static_cast<const uint8_t *>(w->data),first,
                    static_cast<const uint32_t *>(r.storage),input,n,out,y->nb[1]/4,s);
                // Mode 3 packs independent 16-row IQ3_S tiles. Keep the full
                // output pitch so the tail scatter lands in the correct column.
                ggml_tensor rows = *w, dst = *y;
                rows.ne[1]=dst.ne[0]=first;
                muse_hook::run(ctx,&rows,x,&dst,r.mode);
                return cudaPeekAtLastError();
            };
            CUDA_CHECK(r.split->dispatch_with_primary(stream,input,n,out,y->nb[1],primary));
            if (capture==cudaStreamCaptureStatusActive) {
                static const bool logged=[] {
                    GGML_LOG_INFO("Muse IQ2 split head captured on primary stream\n");
                    return true;
                }();
                (void)logged;
            }
            return true;
        }
        switch (n) {
            case 1: CUDA_CHECK(packed_mm<1>(r,x,y,stream)); break;
            case 2: CUDA_CHECK(packed_mm<2>(r,x,y,stream)); break;
            case 3: CUDA_CHECK(packed_mm<3>(r,x,y,stream)); break;
            case 4: CUDA_CHECK(packed_mm<4>(r,x,y,stream)); break;
            case 5: CUDA_CHECK(packed_mm<5>(r,x,y,stream)); break;
            case 6: CUDA_CHECK(packed_mm<6>(r,x,y,stream)); break;
            case 7: CUDA_CHECK(packed_mm<7>(r,x,y,stream)); break;
            case 8: CUDA_CHECK(packed_mm<8>(r,x,y,stream)); break;
            default: return false;
        }
        return true;
    }
    return false;
}
}

void muse_next_weight_release(ggml_backend_buffer_t buffer) {
    using namespace muse_next_graph;
    if (!(flags()&(packed|head))) return;
    auto & state = cache();
    std::lock_guard<std::mutex> guard(state.mutex);
    state.erase(buffer,nullptr);
}

void muse_next_weight_upload(const ggml_tensor * t,const void * src,size_t offset,size_t size) {
    using namespace muse_next_graph;
    if (!(flags()&(packed|head)) || !t || !t->buffer || !t->data ||
        (t->type!=GGML_TYPE_IQ2_S && t->type!=GGML_TYPE_IQ3_S)) return;
    auto & state = cache();
    std::lock_guard<std::mutex> guard(state.mutex);
    state.erase(t->buffer,t->data);
    if (!src || offset || size!=ggml_nbytes(t) || t->view_src || t->op!=GGML_OP_NONE ||
        t->ne[2]!=1 || t->ne[3]!=1 || !ggml_is_contiguous(t)) return;
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device!=0) return;
    const bool is_head = t->type==GGML_TYPE_IQ3_S && (flags()&head) &&
        t->ne[0]==muse_head::k_input_width && t->ne[1]==muse_head::k_vocab_storage_rows;
    const bool is_iq2 = t->type==GGML_TYPE_IQ2_S && (flags()&packed) &&
        !std::strncmp(t->name,"blk.",4) && t->ne[0]>0 && t->ne[0]<=32768 &&
        t->ne[0]%256==0 && t->ne[1]>0 && t->ne[1]<=32768;
    if (!is_head && !is_iq2) return;
    const char * name = std::getenv("MUSE_NEXT_IQ2_TENSOR");
    if (is_iq2 && name && std::strcmp(name,t->name)) return;
    for (const auto & item : state.weights) if (item->type==t->type) return;
    auto r = std::make_unique<resource>(t);
    const auto * bytes = static_cast<const uint8_t *>(src);
    if (is_head ? r->prepare_head(bytes,size) : r->pack_iq2(bytes,size)) {
        GGML_LOG_INFO("Muse next auxiliary weights ready for %s\n", t->name);
        state.weights.push_back(std::move(r));
    }
}
