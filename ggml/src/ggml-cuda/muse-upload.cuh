#pragma once

// Pack the original mmap rows on the card where the projection will run.
// Each warp is responsible for sixteen 256-value blocks, one output
// fragment per lane. Records deliberately match the CPU packers.
namespace muse_upload {
using U=uint32_t;
using S=uint16_t;
using B=uint8_t;
struct I3{
    S d;
    B qs[64];
    B qh[8];
    B sign[32];
    B scale[4];
    __device__ inline U code(int j) const {
        return qs[j] | (((qh[j>>3]>>(j&7))&1)<<8) | (((sign[j>>1]>>(4*(j&1)))&15)<<9);
    }
};
static_assert(sizeof(I3)==110);
__global__ void pack3(const I3 *src,U *out,int K,int M){
    const int nk=K/256;
    const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>=M/16*nk) return;
    const int t=threadIdx.x%4;
    {
        U *h=out+440*i;
        const I3 *b=src+(i/nk)*16*nk+(i%nk);
        {
            const int g=(threadIdx.x%32)>>2;
            const I3 &u=b[g*nk],&v=b[(g+8)*nk];
            if (t==0) {
            h[g]=U(u.d)|(U(v.d)<<16);
            memcpy(h+8+g,u.scale,4); memcpy(h+16+g,v.scale,4);
            }
            {
                U w[13]={};
                #pragma unroll
                for(int j=0;j<8;j++)
                #pragma unroll
                for(int r=0;r<4;r++){
                    const U code=((r&1)?v:u).code(8*j+t+(r&2)*2);
                    const int bit=13*(4*j+r);
                    w[bit/32]|=code<<(bit%32);
                    if((bit&31)>19)w[bit/32+1]|=code>>(32-(bit%32));
                }
                int lane=g*4+t;
                for(int j=0;j<3;j++)memcpy(h+24+128*j+4*lane,w+4*j,16);
                h[408+lane]=w[12];
            }
        }
    }
}

struct IXX {
    S d;
    B lo[64];
    B meta[32];
};
static_assert(sizeof(IXX)==98);
__global__ void packxx(const IXX *src,U *out,int K,int M){
    int nk=K/256;
    const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>=M/16*nk) return;
    const int t=threadIdx.x%4;
    {
        U *h=out+392*i;
        const IXX *b=src+(i/nk)*16*nk+(i%nk);
        {
            const int g=(threadIdx.x%32)>>2;
            const IXX& u=b[g*nk]; const IXX& v=b[(g+8)*nk];
            if (t==0) h[g]=U(u.d)|(U(v.d)<<16);
            U m[2][8];
            memcpy(m[0],u.meta,32);
            memcpy(m[1],v.meta,32);
            for(int r=0;r<2;r++){
                U scales=0;
                for(int j=0;j<8;j++)scales|=(m[r][j]>>28)<<(4*j);
                if (t==0) h[8+g+8*r]=scales;
            }
            {
                U w[12]={};
                #pragma unroll
                for(int j=0;j<8;j++)
                #pragma unroll
                for(int r=0;r<2;r++){
                    const B* q=(r?v:u).lo+8*j+2*t;
                    U code=U(q[0])|(U(q[1])<<8)|(((m[r][j]>>(7*t))&127)<<16);
                    int bit=23*(2*j+r);
                    w[bit>>5]|=code<<(bit&31);
                    if((bit&31)>9)w[(bit>>5)+1]|=code>>(32-(bit&31));
                }
                int lane=g*4+t;
                for(int j=0;j<2;j++)memcpy(h+24+128*j+4*lane,w+4*j,16);
                for(int j=0;j<3;j++)h[280+32*j+lane]=w[8+j];
                ((S*)(h+376))[lane]=S(w[11]);
            }
        }
    }
}

struct I2{
    S d;
    B qs[32],sign[32],qh[8],sc[8];
    __device__ inline U code(int j) const {
        return qs[j] | (((qh[j>>2]>>(2*(j&3)))&3)<<8) | (U(sign[j])<<10);
    }
};
static_assert(sizeof(I2)==82);
__global__ void pack2(const I2 *src,U *out,int K,int M){
    int nk=K/256;
    const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>=M/16*nk) return;
    const int t=threadIdx.x%4;
    {
        U *h=out+328*i;
        const I2 *b=src+(i/nk)*16*nk+(i%nk);
        {
            const int g=(threadIdx.x%32)>>2;
            const I2& u=b[g*nk];const I2& v=b[(g+8)*nk];
            if (t==0) {
            h[g]=U(u.d)|(U(v.d)<<16);
            memcpy(h+8+2*g,u.sc,8);memcpy(h+24+2*g,v.sc,8);
            }
            {
                U w[9]={};
                #pragma unroll
                for(int j=0;j<8;j++)
                #pragma unroll
                for(int r=0;r<2;r++){
                    U code=(r?v:u).code(4*j+t);
                    int bit=18*(2*j+r);
                    w[bit>>5]|=code<<(bit&31);
                    if((bit&31)>14)w[(bit>>5)+1]|=code>>(32-(bit&31));
                }
                int lane=g*4+t;
                for(int j=0;j<2;j++)memcpy(h+40+128*j+4*lane,w+4*j,16);
                h[296+lane]=w[8];
            }
        }
    }
}

struct QK{
 S d,m;
 B sc[12],q[128];
 __device__ inline int scale(int j) const {return j<4 ? (sc[j]&63) : ((sc[j+4]&15)|((sc[j-4]>>6)<<4));}
 __device__ inline int minimum(int j) const {return j<4 ? (sc[4+j]&63) : ((sc[4+j]>>4)|((sc[j]>>6)<<4));}
};
static_assert(sizeof(QK)==144);
__global__ void pack4(const QK *src,U *out,int K,int M){
    const int nk=K/256;
    const int i=(int)(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>=M/16*nk) return;
    const int t=threadIdx.x%4;
    {
        U *h=out+576*i;
        const QK *b=src+(i/nk)*16*nk+(i%nk);
        {
            const int g=(threadIdx.x%32)>>2;
            for(int r=0;r<2;r++){
                const QK& u=b[(g+8*r)*nk];
                if (t==0) {
                h[g+8*r]=U(u.d)|(U(u.m)<<16);
                U w[3]={};
                for(int j=0;j<8;j++){
                    int bit=12*j;
                    U v=u.scale(j)|(u.minimum(j)<<6);
                    w[bit/32]|=v<<(bit%32);
                    if(bit%32>20)w[bit/32+1]|=v>>(32-(bit%32));
                }
                for(int j=0;j<3;j++)h[16+16*j+8*r+g]=w[j];
                }
                for(int j=0;j<4;j++){
                    int lane=g*4+t;
                    U *p=h+64+128*j+4*lane+r;
                    memcpy(p+0,u.q+32*j+4*t,4);memcpy(p+2,u.q+32*j+16+4*t,4);
                }
            }
        }
    }
}

bool run(const void * src, void * dst, int K, int M, int kind, size_t bytes) {
    if (K<=0 || M<=0 || K%256 || M%16 || kind<3 || kind>7 || !bytes || bytes%M) return false;
    // Allocate once per matrix, releasing before the next tensor or graph
    // reservation. Low-memory configurations can still use the CPU path.
    const size_t pitch=bytes/M;
    const size_t chunk_rows=std::min<size_t>(M,16*std::max<size_t>(1,(16u<<20)/(16*pitch)));
    // Reuse yet-unwritten rows in the final allocation as scratch.
    // At most half of the remaining rows can be moved at once. The very
    // last tile uses the original CPU routine, without a new CUDA allocation.
    cudaError_t err=cudaSuccess;
    int start=0;
    while (M-start>=32 && err==cudaSuccess) {
        const int rows=std::min((int)chunk_rows,((M-start)/32)*16);
        const size_t off=pitch*start;
        const int grid=(rows/16*(K/256)+3)/4;
        void * raw=(B*)dst + off + rows*pitch;
        auto * out=(U*)((B*)dst+off);
        err=cudaMemcpyAsync(raw,(const B*)src+off,pitch*rows,cudaMemcpyHostToDevice,cudaStreamPerThread);
        if (err!=cudaSuccess) break;
        if      (kind==7) packxx<<<grid,128,0,cudaStreamPerThread>>>((const IXX*)raw,out,K,rows);
        else if (kind==5) pack2 <<<grid,128,0,cudaStreamPerThread>>>((const I2*)raw,out,K,rows);
        else if (kind==4) pack4 <<<grid,128,0,cudaStreamPerThread>>>((const QK*)raw,out,K,rows);
        else              pack3 <<<grid,128,0,cudaStreamPerThread>>>((const I3*)raw,out,K,rows);
        err=cudaGetLastError();
        start+=rows;
    }
    const auto sync=cudaStreamSynchronize(cudaStreamPerThread);
    return M-start==16 && err==cudaSuccess && sync==cudaSuccess;
}
} // namespace muse_upload
