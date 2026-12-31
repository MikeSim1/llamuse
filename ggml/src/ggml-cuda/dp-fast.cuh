#pragma once
#include "gpu.cuh"
namespace muse_gpu {
template<typename X, bool Transposed=false,bool Gated=false> __global__ void prepif(const X *__restrict__ x, int *__restrict__ px, float *__restrict__ delta, int K, int n, int stride,const float *up=nullptr){
    int t=blockIdx.x, b=blockIdx.y, i=threadIdx.x;
    const X *p=x+(t<n?t:0)*stride+b*256+i*4;
    float f[4];float a=0;
    #pragma unroll
    for (int j=0;j<4;j++) {
        const float value=float(p[j]);
        if constexpr (Gated) {
            const int index=(t<n?t:0)*stride+b*256+i*4+j;
            f[j]=(value/(1.0f+expf(-value)))*up[index];
        } else {
            f[j]=value;
        }
        a=fmaxf(a,fabsf(f[j]));
    }
    #pragma unroll
    for(int j=4;j>0;j>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,j));
    float s=a>0?127.0f/a:0.0f;
    U z=0;
    #pragma unroll
    for(int j=0;j<4;j++)z|=(U(__float2int_rn(s*f[j]))&255u)<<(8*j);
    int stride0=gridDim.x;
    // Eight-token kernels read four adjacent tokens with a single aligned vector load.
    const int qi=Transposed ? (b*64+i)*stride0+t : (b*stride0+t)*64+i;
    const int di=Transposed ? (b*8+(i>>3))*stride0+t : (b*stride0+t)*8+(i>>3);
    px[qi]=(int)z;
    float d=a/127.f;
    if(!(i&7))delta[di]=d;
    float sums=float(__dp4a(0x01010101,int(z),0))*d;
    #pragma unroll
    for(int j=16;j>0;j>>=1)sums+=__shfl_xor_sync(0xffffffffu,sums,j);
    __shared__ float other;
    if(i==32)other=sums;
    __syncthreads();
    // The four lanes of a group each apply one quarter of the block's zero-point correction.
    if(i==0)delta[(K/32)*stride0+b*stride0+t]=(sums+other)*0.25f;
}
template<int W,int NB,bool Enc,bool Paired=false> __global__ void q4f(const B *__restrict__ src, const int *__restrict__ x,const float *__restrict__ delta,float *__restrict__ out,int K,int M,int N,int stride,int os){
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int g=lane>>2,t=lane&3;int nk=K>>8,nt=nk*(M>>4);
    int row=blockIdx.x*16;int token0=blockIdx.y*NB;
    float acc[NB][2]={};
    for(int k=warp;k<nk;k+=W) {
        int it=blockIdx.x*nk+k;
        const B *p=src+(Enc?16384:0)+it*(Enc?1920:2144);
        Tile<Enc,false,Paired>a;a.init(src,nt,it,p,lane);
        float2 sc0=factors(p,g),sc1=factors(p,g+8);
        float dot[NB][2]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            int q0=(int)a.get(4*j),q1=(int)a.get(4*j+1),q2=(int)a.get(4*j+2),q3=(int)a.get(4*j+3);
            #pragma unroll
            for(int r=0;r<NB;r++){
                int off=(k*stride+token0+r)*8+j;
                int a0=x[off*8+t],a1=x[off*8+t+4];float d=delta[off];
                dot[r][0]=fmaf((float)__dp4a(q2,a1,__dp4a(q0,a0,0)),d,dot[r][0]);
                dot[r][1]=fmaf((float)__dp4a(q3,a1,__dp4a(q1,a0,0)),d,dot[r][1]);
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++){
            float norm=delta[(K/32)*stride+k*stride+token0+r];
            acc[r][0]=fmaf(sc0.x,dot[r][0],fmaf(-sc0.y,norm,acc[r][0]));
            acc[r][1]=fmaf(sc1.x,dot[r][1],fmaf(-sc1.y,norm,acc[r][1]));
        }
    }
    __shared__ float red[W*8][NB*2+1];
    #pragma unroll
    for(int r=0;r<NB;r++){
        #pragma unroll
        for(int j=0;j<2;j++){
            float v=acc[r][j];
            v+=__shfl_xor_sync(0xffffffffu,v,2);v+=__shfl_xor_sync(0xffffffffu,v,1);
            if(!t)red[warp*8+g][2*r+j]=v;
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<NB*16;i+=32*W){
        int r=i/16,ix=i%16;float v=0;
        #pragma unroll
        for(int u=0;u<W;u++)v+=red[u*8+ix%8][2*r+ix/8];
        if(token0+r<N)out[(token0+r)*os+row+ix]=v;
    }
}

// The eight-token verification path preserves the original DP4A reductions.
template<bool Bias> __device__ __forceinline__ float q4_as_float(int value) {
    // Each partial dot is bounded by 8*15*128. The bias trick is exact.
    if constexpr (Bias) return __int_as_float(0x4b400000+value)-12582912.f;
    return float(value);
}
template<int W, bool Enc,bool Streaming=false,bool Paired=false,bool Bias=false,int Blocks=0>
__global__ void __launch_bounds__(32*W,(Blocks ? Blocks : (Enc ? (W==2?8:4) : (W==2?6:3)))) q4_vec8(const B *__restrict__ src, const int *__restrict__ x,const float *__restrict__ delta,float *__restrict__ out,int K,int M,int N,int stride,int os){
    constexpr int NB=8;
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int g=lane>>2,t=lane&3;int nk=K>>8,nt=nk*(M>>4);
    int row=blockIdx.x*16;int token0=blockIdx.y*NB;
    float acc[NB][2]={};
    for(int k=warp;k<nk;k+=W) {
        int it=blockIdx.x*nk+k;
        const B *p=src+(Enc?16384:0)+it*(Enc?1920:2144);
        Tile<Enc,Streaming,Paired>a;a.init(src,nt,it,p,lane);
        float2 sc0=factors(p,g),sc1=factors(p,g+8);
        float dot[NB][2]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            int q0=(int)a.get(4*j),q1=(int)a.get(4*j+1),q2=(int)a.get(4*j+2),q3=(int)a.get(4*j+3);
            #pragma unroll
            for(int pack=0;pack<2;pack++){
                const int at=(k*8+j)*stride+token0+4*pack;
                const int *z=x+8*(k*8+j)*stride+token0+4*pack;
                const int4 u0=*(const int4*)(z+t*stride);
                const int4 u1=*(const int4*)(z+(t+4)*stride);
                const float4 du=*(const float4*)(delta+at);
                const int f0[4]={u0.x,u0.y,u0.z,u0.w};
                const int f1[4]={u1.x,u1.y,u1.z,u1.w};
                const float dd[4]={du.x,du.y,du.z,du.w};
                #pragma unroll
                for(int sub=0;sub<4;sub++){
                    int r=4*pack+sub;
                    const int b0=f0[sub],b1=f1[sub];
                    const float dx=dd[sub];
                    dot[r][0]=fmaf(q4_as_float<Bias>(__dp4a(q2,b1,__dp4a(q0,b0,0))),dx,dot[r][0]);
                    dot[r][1]=fmaf(q4_as_float<Bias>(__dp4a(q3,b1,__dp4a(q1,b0,0))),dx,dot[r][1]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++){
            float norm=delta[(K/32)*stride+k*stride+token0+r];
            acc[r][0]=fmaf(sc0.x,dot[r][0],fmaf(-sc0.y,norm,acc[r][0]));
            acc[r][1]=fmaf(sc1.x,dot[r][1],fmaf(-sc1.y,norm,acc[r][1]));
        }
    }
    __shared__ float red[W*8][NB*2+1];
    #pragma unroll
    for(int r=0;r<NB;r++){
        #pragma unroll
        for(int j=0;j<2;j++){
            float v=acc[r][j];
            v+=__shfl_xor_sync(0xffffffffu,v,2);v+=__shfl_xor_sync(0xffffffffu,v,1);
            if(!t)red[warp*8+g][2*r+j]=v;
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<NB*16;i+=32*W){
        int r=i/16,ix=i%16;float v=0;
        #pragma unroll
        for(int u=0;u<W;u++)v+=red[u*8+ix%8][2*r+ix/8];
        if(token0+r<N)out[(token0+r)*os+row+ix]=v;
    }
}
}
