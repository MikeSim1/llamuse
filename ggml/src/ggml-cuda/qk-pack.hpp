#pragma once
#include "iq-pack.hpp"
namespace muse_iq {
struct QK{
 S d,m;
 B sc[12],q[128];
 inline int scale(int j) const {return j<4 ? (sc[j]&63) : ((sc[j+4]&15)|((sc[j-4]>>6)<<4));}
 inline int minimum(int j) const {return j<4 ? (sc[4+j]&63) : ((sc[4+j]>>4)|((sc[j]>>6)<<4));}
};
static_assert(sizeof(QK)==144);
inline void pack4(const QK *src,U *out,int K,int M){
    if(K<=0 || M<=0 || K%256 || M%16) throw std::runtime_error("Q4_K dimensions");
    const int nk=K/256;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(6)
#endif
    for(int i=0;i<M/16*nk;i++){
        U *h=out+576*i;
        const QK *b=src+(i/nk)*16*nk+(i%nk);
        for(int g=0;g<8;g++){
            for(int r=0;r<2;r++){
                const QK& u=b[(g+8*r)*nk];
                h[g+8*r]=U(u.d)|(U(u.m)<<16);
                U w[3]={};
                for(int j=0;j<8;j++){
                    int bit=12*j;
                    U v=u.scale(j)|(u.minimum(j)<<6);
                    w[bit/32]|=v<<(bit%32);
                    if(bit%32>20)w[bit/32+1]|=v>>(32-(bit%32));
                }
                for(int j=0;j<3;j++)h[16+16*j+8*r+g]=w[j];
                for(int t=0;t<4;t++)for(int j=0;j<4;j++){
                    int lane=g*4+t;
                    U *p=h+64+128*j+4*lane+r;
                    memcpy(p+0,u.q+32*j+4*t,4);memcpy(p+2,u.q+32*j+16+4*t,4);
                }
            }
        }
    }
}
}
