#pragma once

#include "../packing/iq2_pack.cuh"
#include <mma.h>
#include <limits>

namespace muse_iq2_tensor {
struct Args {
    const uint8_t * canonical = nullptr;
    muse_iq2_pack::DeviceView packed{};
    const uint64_t * grid = nullptr;
    const float * input = nullptr;
    float * output = nullptr;
    int rows = 0, columns = 0, tokens = 0;
    std::size_t input_stride = 0, output_stride = 0;
    int variant = 0;
};

// Device capability is checked by the caller. Canonical input must be tightly
// packed. Compressed input must be constructed from a validated host packer.
inline bool supports(const Args & a) {
    using namespace muse_iq2_pack;
    if (!a.grid || !a.input || !a.output || a.input == a.output ||
        (reinterpret_cast<std::uintptr_t>(a.grid)%alignof(uint64_t)) ||
        (reinterpret_cast<std::uintptr_t>(a.input)%alignof(float)) ||
        (reinterpret_cast<std::uintptr_t>(a.output)%alignof(float)) ||
        a.rows < 1 || a.rows > 262144 || a.columns < 256 || a.columns > 32768 ||
        a.columns % 256 || a.tokens < 1 || a.tokens > 16 || a.variant < 0 || a.variant > 2 ||
        a.input_stride < unsigned(a.columns) || a.output_stride < unsigned(a.rows) ||
        a.input_stride > std::numeric_limits<std::size_t>::max()/64 ||
        a.output_stride > std::numeric_limits<std::size_t>::max()/64) return false;
    const auto & p = a.packed;
    if (a.canonical) return !p.offsets && !p.payload;
    return p.payload && p.offsets && p.rows == unsigned(a.rows) &&
        p.blocks_per_row == unsigned(a.columns/256) &&
        p.tiles_per_row == (p.blocks_per_row+tile_blocks-1)/tile_blocks &&
        p.layout.sparse && p.layout.sparse + p.layout.dense == block_bytes;
}

namespace detail {
using namespace muse_iq2_pack;

__device__ __forceinline__ unsigned le(const uint8_t * p, unsigned count) {
    unsigned word = 0;
    for (unsigned i=0; i<count; ++i) word |= unsigned(p[i]) << (8*i);
    return word;
}

// Read planes directly from a validated packed tile. Fields for all 32
// blocks share a descriptor and a sparse bitmap. No CTA synchronization
// is needed to access a byte from an arbitrary row.
struct CompressedBlock {
    const uint8_t * tile;
    const Layout & layout;
    unsigned block, pitch;
    __device__ __forceinline__ uint8_t operator[](unsigned plane) const {
        const unsigned index = layout.index[plane];
        if (index < sparse_flag)
            return tile[((2*layout.sparse+3)&~3u) + index*pitch + block];
        const auto * field = tile+le(tile+2*(index-sparse_flag),2);
        const unsigned mask = le(field,4), bit = 1u<<block;
        return mask & bit ? field[4+__popc(mask & (bit-1))] : layout.fill[plane];
    }
};

template<class Block>
__device__ __forceinline__ __half decode(Block block, unsigned i, const uint64_t * grid) {
    const unsigned group = i>>5, subgroup = (i>>3)&3;
    const unsigned code_offset = 4*group+subgroup;
    const unsigned code = unsigned(block[2+code_offset]) |
        (((unsigned(block[66+group])>>(2*subgroup))&3)<<8);
    const unsigned bit = i&7;
    const float magnitude = float(uint8_t(grid[code]>>(8*bit)));
    const bool negative = (block[34+code_offset]>>bit)&1;
    const unsigned scale = (unsigned(block[74+group])>>(4*(subgroup>>1)))&15;
    const auto base = __ushort_as_half(uint16_t(block[0]) | (uint16_t(block[1])<<8));
    return __float2half_rn(__half2float(base)*(0.5f+float(scale))*0.25f*(negative?-magnitude:magnitude));
}

template<bool Packed>
__device__ __forceinline__ __half weight(const Args & a,unsigned row,unsigned index) {
    if (row >= unsigned(a.rows)) return __float2half_rn(0.f);
    const unsigned block = index/256;
    if constexpr (!Packed) {
        const auto * addr = a.canonical + (std::size_t(row)*(a.columns/256)+block)*block_bytes;
        return decode(addr,index%256,a.grid);
    } else {
        const auto & p = a.packed;
        const unsigned t = block/tile_blocks;
        const unsigned remaining = p.blocks_per_row-t*tile_blocks;
        const unsigned pitch = ((remaining < tile_blocks ? remaining : tile_blocks)+3)&~3u;
        const auto * tile = reinterpret_cast<const uint8_t *>(
            p.payload+p.offsets[std::size_t(row)*p.tiles_per_row+t]);
        return decode(CompressedBlock{tile,p.layout,block%tile_blocks,pitch},index%256,a.grid);
    }
}

// Each warp owns 16 output rows. All warps reuse the same 16-wide input
// tile. Converting inside the CTA keeps FP16 copies out of global memory.
template<int Warps,int Tokens,bool Packed>
static __global__ void project(Args a) {
    namespace wmma = nvcuda::wmma;
    constexpr int side = 16, tile = side*side, threads = Warps*32;
    __shared__ __align__(32) __half input_tile[tile];
    __shared__ __align__(32) __half weight_tile[Warps][tile];
    __shared__ __align__(32) float result_tile[Warps][tile];
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const unsigned first = (blockIdx.x*Warps+warp)*side;
    wmma::fragment<wmma::accumulator,side,side,side,float> result;
    wmma::fill_fragment(result,0.f);
    for (int k=0;k<a.columns;k+=side) {
        for (int i=threadIdx.x;i<tile;i+=threads) {
            const int token = i/side;
            const float value = token<Tokens && token<a.tokens ?
                a.input[std::size_t(token)*a.input_stride+k+i%side] : 0.f;
            input_tile[i] = __float2half_rn(value);
        }
        for (int i=lane;i<tile;i+=32)
            weight_tile[warp][i] = weight<Packed>(a,first+i/side,k+i%side);
        __syncthreads();
        wmma::fragment<wmma::matrix_a,side,side,side,__half,wmma::row_major> wf;
        wmma::fragment<wmma::matrix_b,side,side,side,__half,wmma::col_major> xf;
        wmma::load_matrix_sync(wf,weight_tile[warp],side);
        wmma::load_matrix_sync(xf,input_tile,side);
        wmma::mma_sync(result,wf,xf,result);
        __syncthreads();
    }
    wmma::store_matrix_sync(result_tile[warp],result,side,wmma::mem_row_major);
    __syncwarp();
    for (int i=lane;i<tile;i+=32) {
        const int token = i%side;
        const unsigned row = first+i/side;
        if (row<unsigned(a.rows) && token<Tokens && token<a.tokens)
            a.output[std::size_t(token)*a.output_stride+row] = result_tile[warp][i];
    }
}

template<int Warps,int Tokens>
inline void submit(const Args & a,cudaStream_t stream) {
    const unsigned blocks = (a.rows+16*Warps-1)/(16*Warps);
    if (a.canonical) project<Warps,Tokens,false><<<blocks,32*Warps,0,stream>>>(a);
    else project<Warps,Tokens,true><<<blocks,32*Warps,0,stream>>>(a);
}
template<int Warps>
inline void width(const Args & a,cudaStream_t stream) {
    if (a.tokens==1) submit<Warps,1>(a,stream);
    else if (a.tokens<=8) submit<Warps,8>(a,stream);
    else submit<Warps,16>(a,stream);
}
} // namespace detail

inline cudaError_t launch(const Args & a,cudaStream_t stream) {
    if (!supports(a)) return cudaErrorInvalidValue;
    if (a.variant==1 || (!a.variant && a.tokens<=4)) detail::width<2>(a,stream);
    else detail::width<4>(a,stream);
    return cudaPeekAtLastError();
}
} // namespace muse_iq2_tensor
