#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace muse_iq {
using U=uint32_t;
using S=uint16_t;
using B=uint8_t;
struct I3{
    S d;
    B qs[64];
    B qh[8];
    B sign[32];
    B scale[4];
    inline U code(int j) const {
        return qs[j] | (((qh[j>>3]>>(j&7))&1)<<8) | (((sign[j>>1]>>(4*(j&1)))&15)<<9);
    }
};
static_assert(sizeof(I3)==110);
inline void pack3(const I3 *src,U *out,int K,int M){
    if(K<=0 || M<=0 || K%256 || M%16) throw std::runtime_error("IQ3_S dimensions");
    const int nk=K/256;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(6)
#endif
    for(int i=0;i<M/16*nk;i++){
        U *h=out+440*i;
        const I3 *b=src+(i/nk)*16*nk+(i%nk);
        for(int g=0;g<8;g++){
            const I3 &u=b[g*nk],&v=b[(g+8)*nk];
            h[g]=U(u.d)|(U(v.d)<<16);
            memcpy(h+8+g,u.scale,4); memcpy(h+16+g,v.scale,4);
            for(int t=0;t<4;t++){
                U w[13]={};
                for(int j=0;j<8;j++)for(int r=0;r<4;r++){
                    const U code=((r&1)?v:u).code(8*j+t+(r&2)*2);
                    const int bit=13*(4*j+r);
                    w[bit/32]|=code<<(bit%32);
                    if((bit&31)>19)w[bit/32+1]|=code>>(32-(bit%32));
                }
                int lane=g*4+t;
                for(int j=0;j<3;j++)memcpy(h+24+128*j+4*lane,w+4*j,16);
                h[408+lane]=w[12];
            }
        }
    }
}
}
