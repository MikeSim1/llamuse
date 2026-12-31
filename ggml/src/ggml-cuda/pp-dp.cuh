#pragma once
#include "itwo-gpu.cuh"
namespace muse_iq {
// One warp expands one packed 16-row tile. All warps in the block reuse it across TB tokens.
template<int TM,int TB,int R,int C,bool Two>
__global__ void iqpp(const U *__restrict__ src,const int *__restrict__ x,const float *__restrict__ delta,
                     float *__restrict__ out,int K,int N,int stride,int os){
    constexpr int NW=TM*TB/(R*C*32), NR=TM/R;
    static_assert(NW>=TM/16 && NR<=32 && TM%16==0);
    int id=threadIdx.x,warp=id/32,lane=id%32,g=lane>>2,t=lane&3;
    int nk=K>>8,row=blockIdx.x*TM,token0=blockIdx.y*TB;
    int ix=id%NR,iy=token0+(id/NR)*C;
    __shared__ int qa[8][8][TM+1];
    __shared__ int qs[8][TM+1];
    __shared__ float ds[TM];
    float acc[R][C]={};
    for(int k=0;k<nk;k++){
        __syncthreads();
        if(warp<TM/16){
            const U *p=src+(Two?328:440)*((blockIdx.x*(TM/16)+warp)*nk+k);
            U z=p[g];float2 d=__half22float2(*(half2*)&z);
            const int oy=warp*16+g;
            if(t==0){ds[oy]=d.x*(Two?.125f:1.f);ds[oy+8]=d.y*(Two?.125f:1.f);}
            U sc[2][Two?2:1];
            #pragma unroll
            for(int r=0;r<2;r++){
                #pragma unroll
                for(int f=0;f<(Two?2:1);f++)sc[r][f]=p[8+(g+8*r)*(Two?2:1)+f];
            }
            U w[Two?9:13];
            #pragma unroll
            for(int l=0;l<(Two?2:3);l++){
                uint4 v=((const uint4*)(p+(Two?40:24)))[32*l+lane];
                w[4*l]=v.x;w[4*l+1]=v.y;w[4*l+2]=v.z;w[4*l+3]=v.w;
            }
            w[Two?8:12]=p[(Two?296:408)+lane];
            #pragma unroll
            for(int j=0;j<8;j++){
                if constexpr(Two){
                    #pragma unroll
                    for(int r=0;r<2;r++){
                        int bit=18*(2*j+r);
                        U v=w[bit>>5]>>(bit&31);
                        if((bit&31)>14)v|=w[(bit>>5)+1]<<(32-(bit&31));
                        uint64_t mag=__ldg((const unsigned long long*)table2+(v&1023));
                        qa[j][2*t][oy+8*r]=int(signed4(U(mag),v>>10));
                        qa[j][2*t+1][oy+8*r]=int(signed4(U(mag>>32),v>>14));
                        int q=int((sc[r][j>>2]>>(8*(j&3)))&255);
                        if(!t)qs[j][oy+8*r]=q;
                    }
                }else{
                    #pragma unroll
                    for(int r=0;r<4;r++){
                        int bit=13*(4*j+r);
                        U v=w[bit/32]>>(bit%32);
                        if(bit%32>19)v|=w[bit/32+1]<<(32-(bit%32));
                        qa[j][t+2*(r&2)][oy+8*(r&1)]=int(signed4(__ldg(table3+(v&511)),v>>9));
                    }
                    if(!t){
                        qs[j][oy]=1+2*int((sc[0][0]>>(4*j))&15);
                        qs[j][oy+8]=1+2*int((sc[1][0]>>(4*j))&15);
                    }
                }
            }
        }
        __syncthreads();
        float dots[R][C]={};
        #pragma unroll 2
        for(int j=0;j<8;j++){
            int v[R][8],sa[R],sb[R];
            #pragma unroll
            for(int r=0;r<R;r++){
                int q=qs[j][ix+NR*r];
                if constexpr(Two){sa[r]=1+2*(q&15);sb[r]=1+2*(q>>4);}
                else{sa[r]=q;sb[r]=0;}
                #pragma unroll
                for(int b=0;b<8;b++)v[r][b]=qa[j][b][ix+NR*r];
            }
            #pragma unroll
            for(int c=0;c<C;c++){
                const int off=(k*stride+(iy<stride ? iy+c:0))*8+j;
                int4 l=((const int4*)x)[2*off];
                int4 h=((const int4*)x)[2*off+1];
                const float dx=delta[off];
                #pragma unroll
                for(int r=0;r<R;r++){
                    int a=__dp4a(v[r][0],l.x,0);
                    a=__dp4a(v[r][1],l.y,a);a=__dp4a(v[r][2],l.z,a);a=__dp4a(v[r][3],l.w,a);
                    int b=__dp4a(v[r][4],h.x,Two?0:a);
                    b=__dp4a(v[r][5],h.y,b);b=__dp4a(v[r][6],h.z,b);b=__dp4a(v[r][7],h.w,b);
                    int prod=Two ? (a*sa[r]+b*sb[r]) : (b*sa[r]);
                    dots[r][c]=fmaf(float(prod),dx,dots[r][c]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<R;r++)for(int c=0;c<C;c++)acc[r][c]=fmaf(ds[ix+NR*r],dots[r][c],acc[r][c]);
    }
    #pragma unroll
    for(int r=0;r<R;r++)for(int c=0;c<C;c++)if(iy+c<N)out[(iy+c)*os+row+ix+NR*r]=acc[r][c];
}
}
