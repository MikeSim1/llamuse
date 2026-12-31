#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
namespace muse_gpu {
using U=uint32_t;
using S=uint16_t;
using B=uint8_t;
__device__ __forceinline__ float2 factors(const B *p, int r) {
    U z=((const U*)p)[r]; U sc=((const S*)(p+64))[r];
    float2 x=__half22float2(*(const half2*)&z);
    x.x*=float(sc&63);x.y*=float((sc>>8)&63); return x;
}
template<bool Enc,bool Streaming=false,bool Paired=false> struct Tile {
    static_assert(!Paired || !Enc);
    U bits[Enc?14:16];
    const U *table;const U *extra;int ei;
    __device__ __forceinline__ void init(const B *base,int nt,int tile,const B *p,int lane) {
        const uint2 *src=(const uint2*)(p+(Enc?128:96));
        #pragma unroll
        for(int i=0;i<(Enc?7:8);i++){
            const uint2 * ptr=src+i*32+lane;
            uint2 x=Streaming ? __ldcs(ptr) : *ptr;bits[2*i]=x.x;bits[2*i+1]=x.y;
        }
        if(Enc){
            table=(const U*)base;
            const U *offset=(const U*)(base+16384+nt*1920);
            extra=offset+nt+offset[tile];
            U sc=((const S*)(p+64))[lane&15];
            ei=p[96+lane]+256*((sc>>(lane<16?6:14))&3);
        }
    }
    __device__ __forceinline__ U get(int j){
        if constexpr(Paired) return (bits[j/2]>>((j&1)*4))&0x0f0f0f0fu;
        if(!Enc){
            U w=(bits[j/2]>>((j&1)*16))&0xffffu;
            U a=__byte_perm(w,0,0x4140);
            return (a&0x000f000fu)|((a<<4)&0x0f000f00u);
        }
        int b=j*14;
        U z=bits[b/32]>>(b%32);
        if((b%32)>18)z|=bits[b/32+1]<<(32-b%32);
        U r=(z>>4)&1023;
        if(r>=819){
            r=819+16*(r-819)+((extra[ei>>3]>>(4*(ei&7)))&15);ei++;
        }
        U m=table[r];
        return m^((((z&15)*0x00204081u)&0x01010101u)*15);
    }
};
__device__ __forceinline__ U h2q(U q,int high){
    const U magic=0x64006400u; U v=__byte_perm(q,magic,high?0x5352:0x5150);
    half2 f=__hsub2(*(const half2*)&v,*(const half2*)&magic);
    return *(U*)&f;
}
__device__ __forceinline__ void mma(float *d, U a0, U a1,U a2,U a3,U b0,U b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#endif
}
template<typename X> __global__ void prepx(const X *__restrict__ x,half *__restrict__ px,float *__restrict__ sums,int K,int n,int stride){
    int tid=threadIdx.x, t=blockIdx.x, b=blockIdx.y;
    const X *p=x+(t<n?t:0)*stride+b*256+tid*4; half *o=px+(b*gridDim.x+t)*256+tid*4;
    float sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        half h=__float2half_rn(float(p[j]));o[j]=h;sum+=__half2float(h);
    }
    #pragma unroll
    for(int i=16;i>0;i>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,i);
    __shared__ float tmp;
    if(tid==32)tmp=sum; __syncthreads();
    if(tid==0)sums[b*gridDim.x+t]=sum+tmp;
}
template<int W,int NB,bool Enc> __global__ void q4amp(const B *__restrict__ src, const half *__restrict__ x,const float *__restrict__ sums,float *__restrict__ out,int K,int M,int N,int stride,int os){
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int g=lane>>2,t=lane&3;
    int nk=K>>8; int nt=nk*(M>>4);
    int row=blockIdx.x*16;int token0=blockIdx.y*(8*NB);
    float acc[NB][4]={};
    for(int k=warp;k<nk;k+=W) {
        int it=blockIdx.x*nk+k;
        const B *p=src+(Enc?16384:0)+it*(Enc?1920:2144);
        Tile<Enc> a;a.init(src,nt,it,p,lane);
        float2 sc0=factors(p,g),sc1=factors(p,g+8);
        float dot[NB][4]={};
        #pragma unroll
        for(int j=0;j<16;j++) {
            U f0=a.get(2*j),f1=a.get(2*j+1);
            U q0=h2q(f0,0),q1=h2q(f1,0),q2=h2q(f0,1),q3=h2q(f1,1);
            #pragma unroll
            for(int r=0;r<NB;r++){
                int tok=token0+8*r+g;
                uint2 b=((const uint2*)(x+((k*stride+tok)*256)))[4*j+t];
                mma(dot[r],q0,q1,q2,q3,b.x,b.y);
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++){
            int tok=token0+8*r+2*t;
            #pragma unroll
            for(int i=0;i<4;i++){
                float2 dm=i<2?sc0:sc1;
                acc[r][i]=fmaf(dm.x,dot[r][i],fmaf(-dm.y,sums[k*stride+tok+(i&1)],acc[r][i]));
            }
        }
    }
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
}
