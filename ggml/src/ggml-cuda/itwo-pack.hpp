#pragma once
#include "iq-pack.hpp"
namespace muse_iq {
struct I2{
    S d;
    B qs[32],sign[32],qh[8],sc[8];
    inline U code(int j) const {
        return qs[j] | (((qh[j>>2]>>(2*(j&3)))&3)<<8) | (U(sign[j])<<10);
    }
};
static_assert(sizeof(I2)==82);
inline void pack2(const I2 *src,U *out,int K,int M){
    if(K<=0||M<=0||K%256||M%16)throw std::runtime_error("IQ2_S dimensions");
    int nk=K/256;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(6)
#endif
    for(int i=0;i<M/16*nk;i++){
        U *h=out+328*i;
        const I2 *b=src+(i/nk)*16*nk+(i%nk);
        for(int g=0;g<8;g++){
            const I2& u=b[g*nk];const I2& v=b[(g+8)*nk];
            h[g]=U(u.d)|(U(v.d)<<16);
            memcpy(h+8+2*g,u.sc,8);memcpy(h+24+2*g,v.sc,8);
            for(int t=0;t<4;t++){
                U w[9]={};
                for(int j=0;j<8;j++)for(int r=0;r<2;r++){
                    U code=(r?v:u).code(4*j+t);
                    int bit=18*(2*j+r);
                    w[bit>>5]|=code<<(bit&31);
                    if((bit&31)>14)w[(bit>>5)+1]|=code>>(32-(bit&31));
                }
                int lane=g*4+t;
                for(int j=0;j<2;j++)memcpy(h+40+128*j+4*lane,w+4*j,16);
                h[296+lane]=w[8];
            }
        }
    }
}
}
