#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
namespace muse_iq {
using U=uint32_t;
using S=uint16_t;
using B=uint8_t;
static __device__ U table3[8192]={
#include "iq-table.inc"
};
__device__ __forceinline__ int4 imul(U a0,U a1,U a2,U a3,U b0,U b1){
    int4 c={};
#if __CUDA_ARCH__ >=800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+r"(c.x),"+r"(c.y),"+r"(c.z),"+r"(c.w):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#endif
    return c;
}
// With two panels, interleave consecutive pairs of words from tokens t and t+8.
template<bool Paired>
__device__ __forceinline__ int activation_word(int i, int panel) {
    return Paired ? 4*(i >> 1) + 2*panel + (i & 1) : i;
}
template<class X,bool Aff=false,bool XX=false,bool Gated=false,bool Sigmoid=false,bool DualLayout=false,bool Paired=false>
__global__ void act(const X *__restrict__ x,U *__restrict__ data,int K,int n,int stride,const float * __restrict__ up=nullptr,
                     U * __restrict__ alternate=nullptr){
    static_assert(!DualLayout || (!Aff && !XX && !Gated));
    static_assert(!Paired || !Aff);
    int tid=threadIdx.x, t=blockIdx.x, b=blockIdx.y, s=tid>>3, r=tid&7;
    const X *p=x+(t<n?t:0)*stride+b*256+tid*4;
    float a[4],mx=0;
    if constexpr(Gated) {
        const float4 g=*reinterpret_cast<const float4*>(p);
        const float4 u=*reinterpret_cast<const float4*>(up+(p-x));
        const float v[4]={g.x,g.y,g.z,g.w}, h[4]={u.x,u.y,u.z,u.w};
        #pragma unroll
        for(int j=0;j<4;j++){
            const float factor = (Sigmoid ? 1.0f : v[j])/(1.0f+expf(-v[j]));
            a[j]=factor*h[j];
            mx=fmaxf(mx,fabsf(a[j]));
        }
    } else {
        #pragma unroll
        for(int j=0;j<4;j++){a[j]=float(p[j]);mx=fmaxf(mx,fabsf(a[j]));}
    }
    #pragma unroll
    for(int i=4;i>0;i>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,i));
    float inv=mx>0.f?127.f/mx:0.f;
    U q=0;int sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){int v=int(roundf(a[j]*inv));sum+=v;q|=(U(v)&255u)<<(8*j);}
    if(Aff){
        #pragma unroll
        for(int i=4;i>0;i>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,i);
    }
    const int base=Paired ? b*1152 : ((t>>3)*(K>>8)+b)*576;
    U *out=data+base;
    out[activation_word<Paired>(64*s+8*(t&7)+(XX?r:2*(r&3)+(r>>2)),t>>3)]=q;
    if constexpr (DualLayout) {
        alternate += base;
        alternate[activation_word<Paired>(64*s+8*(t&7)+r,t>>3)]=q;
    }
    if(r==0){
        float d=mx>0.f?1.f/inv:0.f;
        if(Aff){
            half2 ds=__floats2half2_rn(d,d*sum);
            out[512+s*8+(t&7)]=*(U*)&ds;
        }else ((float*)out)[activation_word<Paired>(512+s*8+(t&7),t>>3)]=d;
        if constexpr (DualLayout) ((float*)alternate)[activation_word<Paired>(512+s*8+(t&7),t>>3)]=d;
    }
}
template<int W,int NB>
__device__ __forceinline__ void finish(float (&acc)[NB][4],float* __restrict__ out,int N,int os,
        unsigned row_tile=blockIdx.x,unsigned token_tile=blockIdx.y) {
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int row=row_tile*16,token0=token_tile*(8*NB);
    __shared__ float red[W*32][NB*4+1];
    if(W>1){
        #pragma unroll
        for(int r=0;r<NB;r++)for(int j=0;j<4;j++)red[threadIdx.x][4*r+j]=acc[r][j];
        __syncthreads();
        if(warp!=0)return;
    }
    #pragma unroll
    for(int r=0;r<NB;r++){
        #pragma unroll
        for(int j=0;j<4;j++) {
            int tok=token0+8*r+2*t+(j&1);
            float v=acc[r][j];
            #pragma unroll
            for(int w=1;w<W;w++)v+=red[32*w+lane][4*r+j];
            if(tok<N)out[tok*os+row+g+8*(j/2)]=v;
        }
    }
}
template<int W>
__device__ __forceinline__ void verify_finish(float (&acc)[1][4],
        float * __restrict__ out, int N, int os) {
    if constexpr (W > 1) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        __shared__ float4 partial[W - 1][32];
        if (warp != 0) {
            partial[warp - 1][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        }
        __syncthreads();
        if (warp != 0) {
            return;
        }
        #pragma unroll
        for (int w = 0; w < W - 1; ++w) {
            const float4 v = partial[w][lane];
            acc[0][0] += v.x;
            acc[0][1] += v.y;
            acc[0][2] += v.z;
            acc[0][3] += v.w;
        }
    }
    // Same store mapping and same order of FP32 sums as the regular kernel.
    finish<1,1>(acc, out, N, os);
}

// The integer dot of 32 values times the IQ3_S scale has magnitude at
// most 8*42*128*31. This is within the unit-spaced FP32 interval around
// 1.5*2^23, so adding and removing that bias converts it exactly.
template<bool Verify>
__device__ __forceinline__ float iq3_verification_scale(int dot, int scale) {
    if constexpr (Verify) {
        return __int_as_float(0x4b400000 + dot*scale) - 12582912.0f;
    } else {
        return float(dot*scale);
    }
}

// For a single output token only column zero of the 16 x 8 MMA tile
// survives. Broadcast the first 32-byte activation group, accumulate
// the even registers and reduce only the eight lanes that own column 0.
template<int W> __device__ __forceinline__ void one_finish(float (&acc)[1][4], float * out) {
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2;
    float x=acc[0][0], y=acc[0][2];
    if constexpr (W>1) {
        __shared__ float2 sm[W-1][8];
        if (warp && !(lane&3)) sm[warp-1][g]=make_float2(x,y);
        __syncthreads();
        if (warp || (lane&3)) return;
        #pragma unroll
        for (int j=0;j<W-1;++j) { x+=sm[j][g].x; y+=sm[j][g].y; }
    }
    if (!(lane&3)) { out[blockIdx.x*16+g]=x; out[blockIdx.x*16+8+g]=y; }
}

template<int W,int NB,int Mode,bool Verify,bool Single=false>
__device__ __forceinline__ void iq3_body(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os){
    static_assert(!Single || (NB==1 && Verify));
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int nk=K>>8;
    float acc[NB][4]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+440*(blockIdx.x*nk+k);
        U z=Verify ? __ldcs(p+g) : p[g];
        const float2 d=__half22float2(*(half2*)&z);
        U sc0=Verify ? __ldcs(p+8+g) : p[8+g],sc1=Verify ? __ldcs(p+16+g) : p[16+g];
        U w[13];
        #pragma unroll
        for(int j=0;j<3;j++){
            const auto *ptr=((const uint4*)(p+24))+32*j+lane;
            uint4 v= Verify || (NB==1 && W==4) ? __ldcs(ptr) : *ptr;
            w[4*j]=v.x;w[4*j+1]=v.y;w[4*j+2]=v.z;w[4*j+3]=v.w;
        }
        w[12]=Verify || (NB==1 && W==4) ? __ldcs(p+408+lane) : p[408+lane];
        float dot[NB][4]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            U a[4];
            #pragma unroll
            for(int r=0;r<4;r++){
                int bit=13*(4*j+r);
                U v=w[bit/32]>>(bit%32);
                if((bit%32)>19)v|=w[bit/32+1]<<(32-(bit%32));
                if(Mode==0)a[r]=__ldg(table3+(v&8191));
                else{
                    U mag=__ldg(table3+(v&511));
                    U sign=((v>>9)&15)*0x00204081u&0x01010101u;
                    a[r]=(mag^(sign*255u))+sign;
                }
            }
            int s0=1+int((sc0>>(4*j)&15)*2),s1=1+int((sc1>>(4*j)&15)*2);
            #pragma unroll
            for(int r=0;r<NB;r++){
                const U* y=x+((blockIdx.y*NB+r)*nk+k)*576;
                uint2 b=((const uint2*)y)[32*j+(Single?t:lane)];
                float2 ds=((const float2*)(y+512))[j*4+(Single?0:t)];
                int4 c=imul(a[0],a[1],a[2],a[3],b.x,b.y);
                dot[r][0]=fmaf(ds.x,iq3_verification_scale<Verify>(c.x,s0),dot[r][0]);
                if constexpr (!Single) dot[r][1]=fmaf(ds.y,iq3_verification_scale<Verify>(c.y,s0),dot[r][1]);
                dot[r][2]=fmaf(ds.x,iq3_verification_scale<Verify>(c.z,s1),dot[r][2]);
                if constexpr (!Single) dot[r][3]=fmaf(ds.y,iq3_verification_scale<Verify>(c.w,s1),dot[r][3]);
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++)for(int i=0;i<4;i+=(Single?2:1))acc[r][i]=fmaf(i<2?d.x:d.y,dot[r][i],acc[r][i]);
    }
    if constexpr (Single) {
        one_finish<W>(acc,out);
    } else if constexpr (Verify) {
        static_assert(NB == 1);
        verify_finish<W>(acc,out,N,os);
    } else {
        finish<W,NB>(acc,out,N,os);
    }
}
template<int W,int NB,int Mode=0,bool Verify=false>
__global__ void __launch_bounds__(32*W,(
    NB==4 && W==2 ? 7 :
    NB==2 && W==2 ? 12 :
    NB==2 && W==4 ? 4 :
    NB==1 && W==2 ? 12 : NB==1 && W==4 ? 4 : 1)) iq3(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os){
    iq3_body<W,NB,Mode,Verify>(src,x,out,K,N,os);
}
template<int W,int Bound>
__global__ void __launch_bounds__(32*W,Bound) iq3_one(const U * src,const U * x,float * out,int K,int N,int os){
    iq3_body<W,1,1,true,true>(src,x,out,K,N,os);
}
}
