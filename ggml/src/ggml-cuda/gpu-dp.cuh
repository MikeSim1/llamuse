#pragma once
#include "gpu.cuh"
namespace muse_gpu {
template<typename X, bool Transposed=false,bool Gated=false> __global__ void prepi(const X *__restrict__ x, int *__restrict__ px, float *__restrict__ delta, int K, int n, int stride,const float *up=nullptr){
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
    if(!(i&7))delta[di]=a/127.f;
}
template<int W,int NB,bool Enc> __global__ void q4dp(const B *__restrict__ src, const int *__restrict__ x,const float *__restrict__ delta,float *__restrict__ out,int K,int M,int N,int stride,int os){
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int g=lane>>2,t=lane&3;int nk=K>>8,nt=nk*(M>>4);
    int row=blockIdx.x*16;int token0=blockIdx.y*NB;
    float acc[NB][2]={};
    for(int k=warp;k<nk;k+=W) {
        int it=blockIdx.x*nk+k;
        const B *p=src+(Enc?16384:0)+it*(Enc?1920:2144);
        Tile<Enc>a;a.init(src,nt,it,p,lane);
        float2 sc0=factors(p,g),sc1=factors(p,g+8);
        float dot[NB][3]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            int q0=(int)a.get(4*j),q1=(int)a.get(4*j+1),q2=(int)a.get(4*j+2),q3=(int)a.get(4*j+3);
            #pragma unroll
            for(int r=0;r<NB;r++){
                int off=(k*stride+token0+r)*8+j;
                int a0=x[off*8+t],a1=x[off*8+t+4];float d=delta[off];
                dot[r][0]=fmaf((float)__dp4a(q2,a1,__dp4a(q0,a0,0)),d,dot[r][0]);
                dot[r][1]=fmaf((float)__dp4a(q3,a1,__dp4a(q1,a0,0)),d,dot[r][1]);
                dot[r][2]=fmaf((float)__dp4a(0x01010101,a1,__dp4a(0x01010101,a0,0)),d,dot[r][2]);
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++){
            acc[r][0]=fmaf(sc0.x,dot[r][0],fmaf(-sc0.y,dot[r][2],acc[r][0]));
            acc[r][1]=fmaf(sc1.x,dot[r][1],fmaf(-sc1.y,dot[r][2],acc[r][1]));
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
