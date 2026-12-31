#include "xx-pack.hpp"
#include "itwo-pack.hpp"
#include "qk-pack.hpp"
#include "qat.hpp"
#include "muse-q4-pairs.hpp"
#include <cuda_runtime.h>
namespace muse_upload { bool run(const void *, void *, int, int, int, size_t); }
namespace muse_hook {
void upload(const void *src,void *dst,int K,int M,int kind,size_t capacity,const char *name){
    try{
        if (kind==8) {
            if (K%256 || M%16 || capacity!=size_t(K/256)*M*134)throw std::runtime_error("QAT86 size");
            // 16 rows per tile. Keep all fp16 scales and minima bit for bit.
            // A single scale byte pair replaces eight identical 12-bit codes.
            const int nk=K/256;
            const auto * in=static_cast<const muse_iq::QK *>(src);
            std::vector<uint32_t> buf(capacity/4);
            std::atomic<bool> bad(false);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(6)
#endif
            for (int tile=0;tile<(M/16)*nk;tile++) {
                auto * h=buf.data()+536*tile;
                const auto * b=in+(tile/nk)*16*nk+(tile%nk);
                for (int g=0;g<8;g++){
                    uint32_t codes=0;
                    for (int r=0;r<2;r++) {
                        const auto & u=b[(g+8*r)*nk];
                        int sc=u.scale(0), mn=u.minimum(0);
                        for (int j=1;j<8;j++) if (sc!=u.scale(j) || mn!=u.minimum(j))bad=true;
                        h[g+8*r]=uint32_t(u.d)|(uint32_t(u.m)<<16);
                        codes|=uint32_t(sc|(mn<<8))<<(16*r);
                        for (int t=0;t<4;t++) for (int j=0;j<4;j++) {
                            auto * p=h+24+128*j+4*(4*g+t)+r;
                            memcpy(p+0,u.q+32*j+4*t,4);
                            memcpy(p+2,u.q+32*j+16+4*t,4);
                        }
                    }
                    h[16+g]=codes;
                }
            }
            if (bad)throw std::runtime_error("non-uniform draft tensor");
            auto err=cudaMemcpy(dst,buf.data(),capacity,cudaMemcpyHostToDevice);
            if (err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
            if (!strcmp(name,"fc.weight") || !strcmp(name,"blk.4.ffn_down.weight"))
                fprintf(stderr,"Muse QAT86 %s, %zu bytes\n",name,capacity);
            return;
        }
        if(kind>=3){
            if(capacity != size_t(K/256)*M*(kind==7?98:kind==5?82:kind==4?144:110))throw std::runtime_error("IQ size");
            static const bool gpu=std::getenv("MUSE_GPU_PACK")!=nullptr;
            const bool done=gpu && muse_upload::run(src,dst,K,M,kind,capacity);
            if (gpu && !done) fprintf(stderr,"Muse upload CPU fallback %s\n",name);
            if (done) {
                const size_t tail=capacity/M*16;
                const auto * last=(const uint8_t*)src+capacity-tail;
                std::vector<uint32_t> one(tail/4);
                if(kind==7)muse_iq::packxx((const muse_iq::IXX*)last,one.data(),K,16);
                else if(kind==5)muse_iq::pack2((const muse_iq::I2*)last,one.data(),K,16);
                else if(kind==3 || kind==6)muse_iq::pack3((const muse_iq::I3*)last,one.data(),K,16);
                else muse_iq::pack4((const muse_iq::QK*)last,one.data(),K,16);
                if(cudaMemcpy((uint8_t*)dst+capacity-tail,one.data(),tail,cudaMemcpyHostToDevice)!=cudaSuccess)
                    throw std::runtime_error("Muse final row transfer failed");
                return;
            }
            std::vector<uint32_t> buf(capacity/4);
            if(kind==7)muse_iq::packxx(static_cast<const muse_iq::IXX*>(src),buf.data(),K,M);
            else if(kind==5)muse_iq::pack2(static_cast<const muse_iq::I2*>(src),buf.data(),K,M);
            else if(kind==3 || kind==6)muse_iq::pack3(static_cast<const muse_iq::I3*>(src),buf.data(),K,M);
            else muse_iq::pack4(static_cast<const muse_iq::QK*>(src),buf.data(),K,M);
            cudaError_t e=cudaMemcpy(dst,buf.data(),capacity,cudaMemcpyHostToDevice);
            if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
            if(!strcmp(name,"blk.16.ffn_gate.weight") || !strcmp(name,"blk.0.ffn_gate.weight") || !strcmp(name,"blk.0.ffn_down.weight") || !strcmp(name,"blk.4.ffn_gate.weight") || !strcmp(name,"blk.36.ffn_gate.weight") || !strcmp(name,"output.weight"))
                fprintf(stderr,"Muse IQ %s kind %d, %zu bytes\n",name,kind,capacity);
            return;
        }
        auto packed=muse::pack(static_cast<const muse::Q4*>(src),K,M,kind==2);
        if(packed.used>capacity)throw std::runtime_error("capacity");
        if (kind==1 && muse_q4_pairs::enabled()) {
            if (packed.used!=capacity) throw std::runtime_error("Q4 pair size");
            muse_q4_pairs::transform(packed.data.data(),packed.used);
        }
        cudaError_t err=cudaMemcpy(dst,packed.data.data(),packed.used,cudaMemcpyHostToDevice);
        if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
        if(!strcmp(name,"output.weight")||!strcmp(name,"blk.0.ffn_down.weight")||!strcmp(name,"fc.weight"))
            fprintf(stderr,"Muse QAT %s mode %d, %zu bytes\n",name,kind,packed.used);
    }catch(const std::exception&e){
        fprintf(stderr,"Unsupported Muse QAT tensor %s: %s\n",name,e.what());
        fflush(stderr);exit(1);
    }
}
}
