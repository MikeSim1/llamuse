#pragma once
#include "itwo-gpu.cuh"
#include "muse-pair.cuh"
namespace muse_iq {
__device__ __forceinline__ int4 imul16(U a0,U a1,U b0){
    int4 c={};
#if __CUDA_ARCH__ >=800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      :"+r"(c.x),"+r"(c.y),"+r"(c.z),"+r"(c.w):"r"(a0),"r"(a1),"r"(b0));
#endif
    return c;
}
// RTX 3060. Streaming loads keep the small grid and the activations in L1.
// Each warp shares the decoded weights across one, two or eight token panels.
template<int W,int NB,bool Stream,bool Single=false>
__device__ __forceinline__ void iq2_body(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os,bool interleave){
    static_assert(!Single || (NB==1 && Stream));
    const unsigned row_tile = interleave ? blockIdx.y : blockIdx.x;
    const unsigned token_tile = interleave ? blockIdx.x : blockIdx.y;
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    static_assert(NB==1 || NB==2 || NB==8, "8, 16 or 64 columns");
    // Adjacent lanes exchange high and low halves of the same 8-element group.
    int lane2=4*g+2*(t&1)+(t>>1);
    int nk=K>>8;
    float acc[NB][4]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+328*(row_tile*nk+k);
        U z=(Stream ? __ldcs(p+g) : p[g]);
        const float2 d=__half22float2(*(half2*)&z);
        uint2 sc[2]={(Stream ? __ldcs(((const uint2*)(p+8))+g) : ((const uint2*)(p+8))[g]),(Stream ? __ldcs(((const uint2*)(p+24))+g) : ((const uint2*)(p+24))[g])};
        U w[9];
        #pragma unroll
        for(int j=0;j<2;j++){
            uint4 v=(Stream ? __ldcs(((const uint4*)(p+40))+32*j+lane2) : ((const uint4*)(p+40))[32*j+lane2]);
            w[4*j]=v.x;w[4*j+1]=v.y;w[4*j+2]=v.z;w[4*j+3]=v.w;
        }
        w[8]=(Stream ? __ldcs(p+296+lane2) : p[296+lane2]);
        float dot[NB][4]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            U a[4];int sa[2],sb[2];
            #pragma unroll
            for(int r=0;r<2;r++){
                int bit=18*(2*j+r);
                U v=w[bit>>5]>>(bit&31);
                if((bit&31)>14)v|=w[(bit>>5)+1]<<(32-(bit&31));
                uint64_t mag=__ldg((const unsigned long long*)table2+(v&1023));
                U lo=signed4(U(mag),v>>10),hi=signed4(U(mag>>32),v>>14);
                U remote=__shfl_xor_sync(0xffffffffu,(t&1)?lo:hi,1);
                a[r]=(t&1)?remote:lo;a[2+r]=(t&1)?hi:remote;
                U ss=(j<4?sc[r].x:sc[r].y)>>(8*(j&3));
                sa[r]=1+int((ss&15)*2);
                sb[r]=1+int(((ss>>4)&15)*2);
            }
            #pragma unroll
            for(int r=0;r<NB;r+=2){
                uint4 v={};float4 ds={};
                if constexpr(NB==8){
                    const U* y=x+((token_tile*nk+k)*8+j)*576;
                    v=((const uint4*)y)[16*r+lane];
                    ds=((const float4*)(y+512))[r*2+t];
                }else {
                    const U *q=x+((token_tile*NB+r)*nk+k)*576;
                    uint2 b=((const uint2*)q)[32*j+(Single?t:lane)];
                    v.x=b.x;v.y=b.y;
                    float2 d2=((const float2*)(q+512))[j*4+(Single?0:t)];
                    ds.x=d2.x;ds.y=d2.y;
                    if constexpr(NB==2) {
                        const U *q2=q+nk*576;
                        uint2 c=((const uint2*)q2)[32*j+lane];
                        v.z=c.x;v.w=c.y;
                        float2 d3=((const float2*)(q2+512))[j*4+t];
                        ds.z=d3.x;ds.w=d3.y;
                    }
                }
                #pragma unroll
                for(int l=0;l<(NB>1?2:1);l++){
                    int4 u=imul16(a[0],a[1],l?v.z:v.x);
                    int4 w1=imul16(a[2],a[3],l?v.w:v.y);
                    int q0[4]={u.x,u.y,u.z,u.w},q1[4]={w1.x,w1.y,w1.z,w1.w};
                    #pragma unroll
                    for(int i=0;i<4;i+=(Single?2:1)){
                        int m=i>>1;
                        int iv=sa[m]*q0[i]+sb[m]*q1[i];
                        float dx=l?(i&1?ds.w:ds.z):(i&1?ds.y:ds.x);
                        dot[r+l][i]=fmaf(dx,float(iv),dot[r+l][i]);
                    }
                }
            }
        }
        {
            #pragma unroll
            for(int r=0;r<NB;r++)for(int i=0;i<4;i+=(Single?2:1))acc[r][i]=fmaf((i<2?d.x:d.y)*.125f,dot[r][i],acc[r][i]);
        }
    }
    if constexpr (Single) one_finish<W>(acc,out);
    else if constexpr (NB==1 && Stream) verify_finish<W>(acc,out,N,os);
    else finish<W,NB>(acc,out,N,os,row_tile,token_tile);
}
template<int W,int NB,int Bound,bool Stream=false,bool Single=false>
__global__ void __launch_bounds__(32*W,Bound) iq2mma(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os,bool interleave=false){
    iq2_body<W,NB,Stream,Single>(src,x,out,K,N,os,interleave);
}
}
