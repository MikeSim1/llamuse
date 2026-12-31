#pragma once
#include "iq-gpu.cuh"
#include "gpu-dp.cuh"
namespace muse_iq {
static __device__ uint64_t table2[1024]={
#include "iq2-table.inc"
};
__device__ __forceinline__ U signed4(U mag,U bits){
    U signs=((bits&15)*0x00204081u)&0x01010101u;
    return (mag^(signs*255u))+signs;
}
// IQ2_S has byte magnitudes no larger than 43, IQ3_S no larger than 15.
// 8 signed products times a 5-bit scale stay in the unit-spaced FP32
// interval around 1.5*2^23. This preserves the integer conversion exactly.
template<bool Bias>
__device__ __forceinline__ float dp4a_scaled(int v,int s) {
    if constexpr(Bias) return __int_as_float(0x4b400000 + v*s) - 12582912.0f;
    return float(v*s);
}
template<int W,int NB,bool Two,bool Bias=false>
__global__ void __launch_bounds__(32*W,(Two && W==2 && NB==8 ? 6 : 1)) iqdp(const U *__restrict__ src,const int *__restrict__ x,const float *__restrict__ delta,float *__restrict__ out,int K,int N,int stride,int os){
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int nk=K>>8,row=blockIdx.x*16,token0=blockIdx.y*NB;
    float acc[NB][2]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+(Two?328:440)*(blockIdx.x*nk+k);
        U z=p[g];
        float2 d=__half22float2(*(half2*)&z);
        U sc[2][Two?2:1];
        #pragma unroll
        for(int r=0;r<2;r++){
            #pragma unroll
            for(int f=0;f<(Two?2:1);f++)
                sc[r][f]=p[8+(g+8*r)*(Two?2:1)+f];
        }
        U w[Two?9:13];
        #pragma unroll
        for(int l=0;l<(Two?2:3);l++){
            uint4 v=((const uint4*)(p+(Two?40:24)))[32*l+lane];
            w[4*l]=v.x;w[4*l+1]=v.y;w[4*l+2]=v.z;w[4*l+3]=v.w;
        }
        w[Two?8:12]=p[(Two?296:408)+lane];
        float dot[NB][2]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            U a[4];int scale[2];
            if constexpr(Two){
                #pragma unroll
                for(int r=0;r<2;r++){
                    int bit=18*(2*j+r);
                    U v=w[bit>>5]>>(bit&31);
                    if((bit&31)>14)v|=w[(bit>>5)+1]<<(32-(bit&31));
                    uint64_t mag=__ldg((const unsigned long long*)table2+(v&1023));
                    a[r]=signed4(U(mag),v>>10);
                    a[2+r]=signed4(U(mag>>32),v>>14);
                    scale[r]=1+2*int((sc[r][j>>2]>>(8*(j&3)+4*(t>>1)))&15);
                }
            }else{
                #pragma unroll
                for(int r=0;r<4;r++){
                    int bit=13*(4*j+r);
                    U v=w[bit/32]>>(bit%32);
                    if(bit%32>19)v|=w[bit/32+1]<<(32-(bit%32));
                    a[r]=signed4(__ldg(table3+(v&511)),v>>9);
                }
                scale[0]=1+2*int((sc[0][0]>>(4*j))&15);
                scale[1]=1+2*int((sc[1][0]>>(4*j))&15);
            }
            #pragma unroll
            for(int r=0;r<NB;r++){
                int off=(k*stride+token0+r)*8+j;
                int b0,b1;
                if constexpr(Two && W==2 && NB==8) {
                    const int2 pair8=((const int2 *)x)[off*4+t];
                    b0=pair8.x; b1=pair8.y;
                } else {
                    b0=x[off*8+(Two?2*t:t)]; b1=x[off*8+(Two?2*t+1:t+4)];
                }
                float dx=delta[off];
                #pragma unroll
                for(int i=0;i<2;i++){
                    int v=__dp4a(int(a[i+2]),b1,__dp4a(int(a[i]),b0,0));
                    dot[r][i]=fmaf(dp4a_scaled<Bias>(v,scale[i]),dx,dot[r][i]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++){
            acc[r][0]=fmaf(d.x*(Two?0.125f:1.f),dot[r][0],acc[r][0]);
            acc[r][1]=fmaf(d.y*(Two?0.125f:1.f),dot[r][1],acc[r][1]);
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
template<int W,bool Bias=false>
__global__ void __launch_bounds__(32*W,5) iq3_vec8(const U *__restrict__ src,const int *__restrict__ x,const float *__restrict__ delta,float *__restrict__ out,int K,int N,int stride,int os){
    constexpr int NB=8;
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int nk=K>>8,row=blockIdx.x*16,token0=blockIdx.y*NB;
    float acc[NB][2]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+440*(blockIdx.x*nk+k);
        U z=p[g];
        float2 d=__half22float2(*(half2*)&z);
        const U sc[2]={p[8+g],p[16+g]};
        U w[13];
        #pragma unroll
        for(int l=0;l<3;l++){
            uint4 v=((const uint4*)(p+24))[32*l+lane];
            w[4*l]=v.x;w[4*l+1]=v.y;w[4*l+2]=v.z;w[4*l+3]=v.w;
        }
        w[12]=p[408+lane];
        float dot[NB][2]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            U a[4];int scale[2];
            #pragma unroll
            for(int r=0;r<4;r++){
                int bit=13*(4*j+r);
                U v=w[bit/32]>>(bit%32);
                if(bit%32>19)v|=w[bit/32+1]<<(32-(bit%32));
                a[r]=signed4(__ldg(table3+(v&511)),v>>9);
            }
            scale[0]=1+2*int((sc[0]>>(4*j))&15);
            scale[1]=1+2*int((sc[1]>>(4*j))&15);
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
                    #pragma unroll
                    for(int i=0;i<2;i++){
                        int v=__dp4a(int(a[i+2]),b1,__dp4a(int(a[i]),b0,0));
                        dot[r][i]=fmaf(dp4a_scaled<Bias>(v,scale[i]),dx,dot[r][i]);
                    }
                }
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++){
            acc[r][0]=fmaf(d.x,dot[r][0],acc[r][0]);
            acc[r][1]=fmaf(d.y,dot[r][1],acc[r][1]);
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
