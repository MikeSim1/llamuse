#pragma once
#include "iq-gpu.cuh"
namespace muse_iq {
template<int W,int NB,bool Uniform=false,bool Small=false>
__global__ void __launch_bounds__(32*W,(
    NB==4 && W==2 ? 7 :
    NB==2 && W==2 ? 10 :
    NB==2 && W==4 ? 5 :
    NB==1 && W==2 ? 12 : NB==1 && W==4 ? (Small ? 6 : 8) : 1)) qk4(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os){
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int nk=K>>8;
    float acc[NB][4]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+(Uniform?536:576)*(blockIdx.x*nk+k);
        U z0=p[g],z1=p[8+g];
        float2 d[2]={__half22float2(*(half2*)&z0),__half22float2(*(half2*)&z1)};
        [[maybe_unused]] U w[2][3];
        [[maybe_unused]] U codes=0;
        if constexpr(Uniform) codes=p[16+g];
        else {
            #pragma unroll
            for(int r=0;r<2;r++)for(int j=0;j<3;j++)w[r][j]=p[16+16*j+8*r+g];
        }
        float dot[NB][4]={},mn[NB][4]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            const auto *ptr=((const uint4*)(p+(Uniform?24:64)))+32*(j>>1)+lane;
            uint4 q= NB==1 && W==4 ? __ldcs(ptr) : *ptr;
            int shift=4*(j&1);
            U a0=(q.x>>shift)&0x0f0f0f0fu,a1=(q.y>>shift)&0x0f0f0f0fu;
            U a2=(q.z>>shift)&0x0f0f0f0fu,a3=(q.w>>shift)&0x0f0f0f0fu;
            int sc[2];float ms[2];
            #pragma unroll
            for(int r=0;r<2;r++){
                if constexpr(Uniform) {
                    sc[r]=(codes>>(16*r))&63;
                    ms[r]=float((codes>>(16*r+8))&63);
                } else {
                    int bit=12*j;
                    U v=w[r][bit/32]>>(bit%32);
                    if(bit%32>20)v|=w[r][bit/32+1]<<(32-(bit%32));
                    sc[r]=v&63;ms[r]=float((v>>6)&63);
                }
            }
            #pragma unroll
            for(int r=0;r<NB;r++){
                const U* y=x+((blockIdx.y*NB+r)*nk+k)*576;
                uint2 b=((const uint2*)y)[32*j+lane];
                uint2 zz=((const uint2*)(y+512))[j*4+t];
                float2 ds[2]={__half22float2(*(half2*)&zz.x),__half22float2(*(half2*)&zz.y)};
                int4 c=imul(a0,a1,a2,a3,b.x,b.y);
                int iv[4]={c.x,c.y,c.z,c.w};
                #pragma unroll
                for(int u=0;u<4;u++){
                    dot[r][u]=fmaf(ds[u&1].x,float(iv[u]*sc[u>>1]),dot[r][u]);
                    mn[r][u]=fmaf(ds[u&1].y,ms[u>>1],mn[r][u]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++)for(int i=0;i<4;i++)acc[r][i]=fmaf(d[i>>1].x,dot[r][i],fmaf(-d[i>>1].y,mn[r][i],acc[r][i]));
    }
    if constexpr (Small) {
        static_assert(NB==1 && W==4 && !Uniform);
        verify_finish<W>(acc,out,N,os);
    } else {
        finish<W,NB>(acc,out,N,os);
    }
}
}
