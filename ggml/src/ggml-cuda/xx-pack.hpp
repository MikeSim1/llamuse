#pragma once
#include "iq-pack.hpp"
namespace muse_iq {
struct IXX {
    S d;
    B lo[64];
    B meta[32];
};
static_assert(sizeof(IXX)==98);
inline void packxx(const IXX *src,U *out,int K,int M){
    if(K<=0||M<=0||K%256||M%16)throw std::runtime_error("IQ3_XXS dimensions");
    int nk=K/256;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(6)
#endif
    for(int i=0;i<M/16*nk;i++){
        U *h=out+392*i;
        const IXX *b=src+(i/nk)*16*nk+(i%nk);
        for(int g=0;g<8;g++){
            const IXX& u=b[g*nk]; const IXX& v=b[(g+8)*nk];
            h[g]=U(u.d)|(U(v.d)<<16);
            U m[2][8];
            memcpy(m[0],u.meta,32);
            memcpy(m[1],v.meta,32);
            for(int r=0;r<2;r++){
                U scales=0;
                for(int j=0;j<8;j++)scales|=(m[r][j]>>28)<<(4*j);
                h[8+g+8*r]=scales;
            }
            for(int t=0;t<4;t++){
                U w[12]={};
                for(int j=0;j<8;j++)for(int r=0;r<2;r++){
                    const B* q=(r?v:u).lo+8*j+2*t;
                    U code=U(q[0])|(U(q[1])<<8)|(((m[r][j]>>(7*t))&127)<<16);
                    int bit=23*(2*j+r);
                    w[bit>>5]|=code<<(bit&31);
                    if((bit&31)>9)w[(bit>>5)+1]|=code>>(32-(bit&31));
                }
                int lane=g*4+t;
                for(int j=0;j<2;j++)memcpy(h+24+128*j+4*lane,w+4*j,16);
                for(int j=0;j<3;j++)h[280+32*j+lane]=w[8+j];
                ((S*)(h+376))[lane]=S(w[11]);
            }
        }
    }
}
}
