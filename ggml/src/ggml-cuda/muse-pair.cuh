#pragma once
#include "xx-gpu.cuh"
#include "../muse-38kn-prefill.h"
namespace muse_iq {
// Direct quantization into the register order for two adjacent m16n8k32 operations.
template<class X,bool XX,bool Aff=false,bool Gated=false,bool Rotate=false,bool Sigmoid=false>
__global__ void act64(const X *__restrict__ x,U *__restrict__ data,int K,int n,int stride,const float * __restrict__ up=nullptr){
    static_assert(!Rotate || !Aff);
    static_assert(!Sigmoid || Gated);
    int tid=threadIdx.x, t=blockIdx.x, b=blockIdx.y, s=tid>>3, r=tid&7;
    const X *p=x+(t<n?t:0)*stride+b*256+tid*4;
    float a[4],mx=0;
    if constexpr (Gated) {
        // Align the two FP32 vector reads. Keep FP32 activation until quantization.
        const float4 g=*reinterpret_cast<const float4*>(p);
        const float4 u=*reinterpret_cast<const float4*>(up+(p-x));
        const float v[4]={g.x,g.y,g.z,g.w}, h[4]={u.x,u.y,u.z,u.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float factor = (Sigmoid ? 1.0f : v[j])/(1.0f + expf(-v[j]));
            a[j] = factor*h[j];
            mx = fmaxf(mx, fabsf(a[j]));
        }
    } else {
        #pragma unroll
        for(int j=0;j<4;j++){a[j]=float(p[j]);mx=fmaxf(mx,fabsf(a[j]));}
    }
    if constexpr (Rotate) {
        const auto h = muse38kn::prefill::hadamard4(muse38kn::prefill::vector4<float>{
            0.5f * a[0], 0.5f * a[1], 0.5f * a[2], 0.5f * a[3],
        });
        a[0] = h.x; a[1] = h.y; a[2] = h.z; a[3] = h.w;
        mx = fmaxf(fmaxf(fabsf(h.x), fabsf(h.y)), fmaxf(fabsf(h.z), fabsf(h.w)));
    }
    #pragma unroll
    for(int i=4;i>0;i>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,i));
    float inv=mx>0.f?127.f/mx:0.f;
    U q=0;int sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){int v=int(roundf(a[j]*inv));sum+=v;q|=(U(v)&255u)<<(8*j);}
    // 576 words for a 64-column, 32-wide K group of quantized activations and scales.
    U *out=data+(((t>>6)*(K>>8)+b)*8+s)*576;
    const int v=XX ? r : 2*(r&3)+(r>>2);
    const int c=((t>>4)&3)*128+(t&7)*16+((t>>3)&1)*2;
    out[c+(v>>1)*4+(v&1)]=q;
    if constexpr (Aff) {
        #pragma unroll
        for(int i=4;i>0;i>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,i);
    }
    if(r==0){
        const int d=((t>>4)&3)*16+((t&7)>>1)*4+((t>>3)&1)*2+(t&1);
        const float dx=mx>0.f?1.f/inv:0.f;
        if constexpr(Aff) {
            half2 ds=__floats2half2_rn(dx,dx*sum);
            out[512+d]=*(U*)&ds;
        } else ((float*)(out+512))[d]=dx;
    }
}

// IQ3_S four-byte magnitudes sum to at most 42. The IQ3_XXS table
// contains only even bytes, so halve them exactly here and double the
// final scale. Its four-byte sum is then at most 81. The 32-element
// signed dot times the subgroup scale is bounded by 8*81*128*31,
// within the unit-spaced FP32 interval around 1.5*2^23.
__device__ __forceinline__ float muse_scaled_dot(int dot, int scale) {
    return __int_as_float(0x4b400000 + dot*scale) - 12582912.0f;
}

// The launch bound leaves room for enough independent warps to hide table reads.
// K splitting matches the existing reduction order. Weights retain their original packing.
template<int W,int Bounds,bool XX,bool Full=false>
__global__ void __launch_bounds__(32*W,Bounds) iqpair(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os,bool interleave=false){
    const unsigned row_tile = interleave ? blockIdx.y : blockIdx.x;
    const unsigned token_tile = interleave ? blockIdx.x : blockIdx.y;
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    constexpr int NB=8;
    int nk=K>>8;
    float acc[NB][4]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+(XX ? 392 : 440)*(row_tile*nk+k);
        U z=p[g];
        const float2 d=__half22float2(*(half2*)&z);
        U sc0=p[8+g],sc1=p[16+g];
        U w[13];
        if constexpr (XX) {
            #pragma unroll
            for(int j=0;j<2;j++){
                uint4 v=((const uint4*)(p+24))[32*j+lane];
                w[4*j]=v.x;w[4*j+1]=v.y;w[4*j+2]=v.z;w[4*j+3]=v.w;
            }
            #pragma unroll
            for(int j=0;j<3;j++)w[8+j]=p[280+32*j+lane];
            w[11]=((const S*)(p+376))[lane];
        } else {
            #pragma unroll
            for(int j=0;j<3;j++){
                uint4 v=((const uint4*)(p+24))[32*j+lane];
                w[4*j]=v.x;w[4*j+1]=v.y;w[4*j+2]=v.z;w[4*j+3]=v.w;
            }
            w[12]=p[408+lane];
        }
        float dot[NB][4]={};
        #pragma unroll
        for(int j=0;j<8;j++){
            U a[4];
            if constexpr (XX) {
                #pragma unroll
                for(int r=0;r<2;r++){
                    int bit=23*(2*j+r);
                    U v=w[bit/32]>>(bit%32);
                    if((bit%32)>9)v|=w[bit/32+1]<<(32-(bit%32));
                    U signs=(v>>16)&127;
                    signs|=(__popc(signs)&1)<<7;
                    a[r]=apply_sign(__ldg(tablexx+(v&255))>>1,signs);
                    a[2+r]=apply_sign(__ldg(tablexx+((v>>8)&255))>>1,signs>>4);
                }
            } else {
                #pragma unroll
                for(int r=0;r<4;r++){
                    int bit=13*(4*j+r);
                    U v=w[bit/32]>>(bit%32);
                    if((bit%32)>19)v|=w[bit/32+1]<<(32-(bit%32));
                    if constexpr(Full)a[r]=__ldg(table3+(v&8191));
                    else{
                        U mag=__ldg(table3+(v&511));
                        U sign=((v>>9)&15)*0x00204081u&0x01010101u;
                        a[r]=(mag^(sign*255u))+sign;
                    }
                }
            }
            int s0=1+int((sc0>>(4*j)&15)*2),s1=1+int((sc1>>(4*j)&15)*2);
            const U* y=x+((token_tile*nk+k)*8+j)*576;
            #pragma unroll
            for(int r=0;r<NB;r+=2){
                const uint4 v=((const uint4*)y)[16*r+lane];
                const float4 ds=((const float4*)(y+512))[r*2+t];
                #pragma unroll
                for(int pair=0;pair<2;++pair){
                    int4 c=imul(a[0],a[1],a[2],a[3],pair?v.z:v.x,pair?v.w:v.y);
                    const float2 scale=pair ? make_float2(ds.z,ds.w):make_float2(ds.x,ds.y);
                    dot[r+pair][0]=fmaf(scale.x,muse_scaled_dot(c.x,s0),dot[r+pair][0]);
                    dot[r+pair][1]=fmaf(scale.y,muse_scaled_dot(c.y,s0),dot[r+pair][1]);
                    dot[r+pair][2]=fmaf(scale.x,muse_scaled_dot(c.z,s1),dot[r+pair][2]);
                    dot[r+pair][3]=fmaf(scale.y,muse_scaled_dot(c.w,s1),dot[r+pair][3]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<NB;r++)for(int i=0;i<4;i++)acc[r][i]=fmaf((i<2?d.x:d.y)*(XX ? 0.5f : 1.0f),dot[r][i],acc[r][i]);
    }
    finish<W,NB>(acc,out,N,os,row_tile,token_tile);
}

// Q4_K has independent scale and minimum terms per group. Unpack the
// paired activation scale and sum, then apply both terms in FP32.
template<int W,int NB,int Bound>
__global__ void __launch_bounds__(32*W,Bound) qpair(const U *__restrict__ src,const U *__restrict__ x,float *__restrict__ out,int K,int N,int os,bool interleave=false){
    const unsigned row_tile = interleave ? blockIdx.y : blockIdx.x;
    const unsigned token_tile = interleave ? blockIdx.x : blockIdx.y;
    static_assert(NB==8, "Q4_K uses 64-column activation panels");
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int nk=K>>8;
    float acc[NB][4]={};
    for(int k=warp;k<nk;k+=W){
        const U *p=src+576*(row_tile*nk+k);
        U z0=p[g],z1=p[8+g];
        float2 d[2]={__half22float2(*(half2*)&z0),__half22float2(*(half2*)&z1)};
        U w[2][3];
        #pragma unroll
        for(int r=0;r<2;r++)for(int j=0;j<3;j++)w[r][j]=p[16+16*j+8*r+g];

        #pragma unroll
        for(int j=0;j<8;j++){
            uint4 q=((const uint4*)(p+64))[32*(j>>1)+lane];
            int shift=4*(j&1);
            U a0=(q.x>>shift)&0x0f0f0f0fu,a1=(q.y>>shift)&0x0f0f0f0fu;
            U a2=(q.z>>shift)&0x0f0f0f0fu,a3=(q.w>>shift)&0x0f0f0f0fu;
            int sc[2];float ms[2];
            #pragma unroll
            for(int r=0;r<2;r++){
                int bit=12*j;
                U v=w[r][bit/32]>>(bit%32);
                if(bit%32>20)v|=w[r][bit/32+1]<<(32-(bit%32));
                sc[r]=v&63;ms[r]=float((v>>6)&63);
            }
            #pragma unroll
            for(int r=0;r<NB;r+=2){
                const U* y=x+((token_tile*nk+k)*8+j)*576;
                const uint4 v=((const uint4*)y)[16*r+lane];
                const uint4 z=((const uint4*)(y+512))[r*2+t];
                #pragma unroll
                for(int pair=0;pair<2;pair++){
                    int4 c=imul(a0,a1,a2,a3,pair?v.z:v.x,pair?v.w:v.y);
                    U z0=pair?z.z:z.x,z1=pair?z.w:z.y;
                    float2 scale[2]={__half22float2(*(half2*)&z0),__half22float2(*(half2*)&z1)};
                    int ar[4]={c.x,c.y,c.z,c.w};
                    #pragma unroll
                    for(int i=0;i<4;i++) {
                        int h=i>>1;
                        float2 ft=scale[i&1];
                        float &ov=acc[r+pair][i];
                        ov=fmaf(ft.x*(d[h].x*float(sc[h])),float(ar[i]),fmaf(-ft.y,d[h].y*ms[h],ov));
                    }
                }
            }
        }
    }
    finish<W,NB>(acc,out,N,os,row_tile,token_tile);
}
}
