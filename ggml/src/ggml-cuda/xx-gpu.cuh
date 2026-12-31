#pragma once
#include "iq-gpu.cuh"
namespace muse_iq {
static __device__ U tablexx[256]={
#include "xx-table.inc"
};
__device__ __forceinline__ U apply_sign(U mag,U bits) {
    U signs=((bits&15)*0x00204081u)&0x01010101u;
    return (mag^(signs*255u))+signs;
}
template<int W,int NB,bool Verify,bool Single>
__device__ __forceinline__ void ixx_body(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os){
    static_assert(!Single || (Verify && NB==1));
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int nk=K>>8;
    float acc[NB][4]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+392*(blockIdx.x*nk+k);
        U z=Verify ? __ldcs(p+g) : p[g];
        const float2 d=__half22float2(*(half2*)&z);
        U sc0=Verify ? __ldcs(p+8+g) : p[8+g],sc1=Verify ? __ldcs(p+16+g) : p[16+g];
        U w[12];
        #pragma unroll
        for(int j=0;j<2;j++){
            const auto *ptr=((const uint4*)(p+24))+32*j+lane;
            uint4 v=Verify ? __ldcs(ptr) : *ptr;
            w[4*j]=v.x;w[4*j+1]=v.y;w[4*j+2]=v.z;w[4*j+3]=v.w;
        }
        #pragma unroll
        for(int j=0;j<3;j++)w[8+j]=Verify ? __ldcs(p+280+32*j+lane) : p[280+32*j+lane];
        const auto *remainder=((const S*)(p+376))+lane;
        w[11]=Verify ? __ldcs(remainder) : *remainder;
        float dot[NB][4]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            U a[4];
            #pragma unroll
            for(int r=0;r<2;r++){
                int bit=23*(2*j+r);
                U v=w[bit/32]>>(bit%32);
                if((bit%32)>9)v|=w[bit/32+1]<<(32-(bit%32));
                U signs=(v>>16)&127;
                signs|=(__popc(signs)&1)<<7;
                a[r]=apply_sign(__ldg(tablexx+(v&255)),signs);
                a[2+r]=apply_sign(__ldg(tablexx+((v>>8)&255)),signs>>4);
            }
            int s0=1+int((sc0>>(4*j)&15)*2),s1=1+int((sc1>>(4*j)&15)*2);
            #pragma unroll
            for(int r=0;r<NB;r++){
                const U* y=x+((blockIdx.y*NB+r)*nk+k)*576;
                uint2 b=((const uint2*)y)[32*j+(Single?t:lane)];
                float2 ds=((const float2*)(y+512))[j*4+(Single?0:t)];
                int4 c=imul(a[0],a[1],a[2],a[3],b.x,b.y);
                dot[r][0]=fmaf(ds.x,float(c.x*s0),dot[r][0]);
                if constexpr(!Single) dot[r][1]=fmaf(ds.y,float(c.y*s0),dot[r][1]);
                dot[r][2]=fmaf(ds.x,float(c.z*s1),dot[r][2]);
                if constexpr(!Single) dot[r][3]=fmaf(ds.y,float(c.w*s1),dot[r][3]);
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++)for(int i=0;i<4;i+=(Single?2:1))acc[r][i]=fmaf((i<2?d.x:d.y)*0.25f,dot[r][i],acc[r][i]);
    }
    if constexpr(Single) one_finish<W>(acc,out);
    else finish<W,NB>(acc,out,N,os);
}
template<int W,int NB,int Mode=0,bool Verify=false,int Single=0>
__global__ void __launch_bounds__(32*W,(
    Single ? Single :
    NB==4 && W==2 ? 7 :
    NB==2 && W==2 ? 10 :
    NB==2 && W==4 ? 5 :
    NB==1 && W==2 ? 12 : NB==1 && W==4 ? 6 : 1)) ixx(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os) {
    ixx_body<W,NB,Verify,Single!=0>(src,x,out,K,N,os);
}
}
