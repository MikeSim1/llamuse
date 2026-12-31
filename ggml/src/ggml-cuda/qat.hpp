#pragma once
#include "pack.hpp"
#include <atomic>
namespace muse {
struct Header {
    uint32_t dm[16];
    uint16_t sc[16];
};
static_assert(sizeof(Header)==96,"header alignment");
// The common 819 combinations of four magnitudes use 10 bits. Other combinations
// use their 10-bit escape prefix and an extra nibble in a separate stream.
inline size_t bytes_needed(int K, int M, bool encoded){
    size_t tiles=size_t(K/256)*(M/16);
    return (encoded ? (tiles*2032+16384+64) : tiles*2144);
}
struct Packed {
    std::vector<uint8_t> data;
    size_t used=0;
};
inline Packed pack(const Q4 *src,int K,int M,bool encoded,bool verify=false) {
    if(K%256||M%16)throw std::runtime_error("unsupported matrix size");
    int nk=K/256,nt=nk*(M/16);
    static const Dict dict;
    Packed ret; ret.data.resize(bytes_needed(K,M,encoded));
    u8 *dest=ret.data.data();
    u32 *lut=(u32*)dest;
    u32 *offsets=(u32*)(dest+16384+nt*1920);
    u32 *ext=offsets+nt;
    std::atomic<uint32_t> used(0); std::atomic<int> bad(0);
    if(encoded) {
        memcpy(lut,dict.decode,16384);
        ext=(u32*)(dest+16384+nt*(4+1920));
    }
    u8 *tiles=encoded?dest+16384:dest;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(6)
#endif
    for(int it=0;it<nt;it++){
        const Q4 *src0=src+(it/nk)*16*nk+it%nk;
        u8 *out=tiles+(size_t)it*(encoded?1920:2144);
        Header&h=*(Header*)out;
        u32 *bits=(u32*)(out+(encoded?128:96));
        u8 *pos=out+96;
        for(int i=0;i<16;i++){
            const Q4 &a=src0[i*nk];
            if(!a.uniform())bad=1;
            h.dm[i]=a.d+(u32(a.m)<<16);h.sc[i]=u16(a.scale()|(a.minscale()<<8));
        }
        u32 tmp[140]={};int tail=0;

        for(int lane=0;lane<32;lane++){
            if(encoded) {
                pos[lane]=u8(tail);h.sc[lane&15]|=u16((tail>>8)<<(lane<16?6:14));
            }
            u32 row[16]={};
            for(int j=0;j<32;j++){
                int r=(lane>>2)+(j&1)*8;
                int col=16*(j/2)+(lane&3)*4;
                const Q4 &w=src0[r*nk];
                u16 value=w.group4(col); u32 code=value;
                if(encoded) {
                    unsigned full=dict.codes[value];
                    int rank=full/16;code=full;
                    if(rank>=819){
                        code=(819+((rank-819)>>4))*16+(full&15);
                        if(code>=16384)bad=3;
                        tmp[tail/8]|=u32((rank-819)&15)<<(4*(tail%8));
                        tail++;
                    }
                    int b=j*14;
                    row[b/32]|=code<<(b%32);
                    if(b%32>18)row[b/32+1]|=code>>(32-b%32);
                } else row[j/2]|=(code<<((j&1)*16));
            }
            for(int s=0;s<(encoded?14:16);s++)bits[(s/2)*64+lane*2+(s&1)]=row[s];
        }
        if(encoded) {
            int n=(tail+7)/8;
            u32 et=used.fetch_add(n);
            if((size_t(ext-(u32*)dest)+size_t(et)+n)*4+32>ret.data.size()) {bad=4;continue;}
            offsets[it]=et;
            memcpy(ext+et,tmp,n*4);
        }
        if(verify) {
            for(int lane=0;lane<32;lane++){
                int ei=encoded?pos[lane]+256*((h.sc[lane&15]>>(lane<16?6:14))&3):0;
                for(int j=0;j<32;j++){
                    int r=(lane>>2)+(j&1)*8;
                    int col=16*(j/2)+(lane&3)*4;
                    const Q4 &w=src0[r*nk];
                    int off=j*(encoded?14:16);
                    auto get=[&](int x)->u32{return bits[(x/2)*64+lane*2+(x&1)];};
                    u32 v=get(off/32)>>(off%32);
                    if((off%32)>18)v|=get(off/32+1)<<(32-off%32);
                    if(encoded) {
                        v&=16383;
                        int rank=v>>4;
                        if(rank>=819){
                            rank=819+16*(rank-819)+((ext[offsets[it]+ei/8]>>(4*(ei%8)))&15);ei++;
                        }
                        v=lut[rank]^(((((v&15)*0x00204081u)&0x01010101u))*15);
                    }
                    for(int q=0;q<4;q++)if(((v>>((encoded?8:4)*q))&15)!=w.at(col+q) && !bad.exchange(5))fprintf(stderr,"fail tile %d lane %d j %d q %d tail %d ei %d offset %d orig %d decoded %x\n",it,lane,j,q,tail,ei,offsets[it],w.at(col+q),v);
                    if((h.dm[r]&65535)!=w.d || (h.dm[r]>>16)!=w.m || (h.sc[r]&63)!=w.scale() || ((h.sc[r]>>8)&63)!=w.minscale()) bad=6;
                }
            }
        }
    }
    if(bad)throw std::runtime_error("packing check "+std::to_string((int)bad));
    ret.used=encoded?(size_t)((u8*)ext-dest)+4*used+32:ret.data.size();
    return ret;
}
}


