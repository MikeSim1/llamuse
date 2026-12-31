#pragma once

#include "common.cuh"

// Adjacent post-norm, residual add and pre-norm in the Muse decoder.
// Both the residual and the normalized activation are live after this
// operation. Match the float4 grouping, warp tree, and dynamic divisor of
// rms_norm_f32<float,1024,4,true,...> in norm.cu.
namespace muse38kn::cross_layer {
static __device__ __forceinline__ float contribution(float4 v) {
    return v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
}
constexpr int width = 6656;
constexpr int activation_words = 576;
static_assert(width % (32 * 4) == 0);

template<bool Affine, bool Straight, bool Paired>
static __device__ __forceinline__ void store_activation(float4 source, uint32_t * packed,
                                                       int vector, int token, int tokens) {
    const int lane = vector & 7;
    const int block = vector >> 6;
    const int group = (vector >> 3) & 7;
    const float values[4] = {source.x, source.y, source.z, source.w};
    float maximum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) maximum = fmaxf(maximum, fabsf(values[i]));
    #pragma unroll
    for (int bit = 4; bit; bit >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, bit));
    }
    const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
    uint32_t bytes = 0;
    [[maybe_unused]] int sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int value = int(roundf(values[i] * inverse));
        bytes |= (uint32_t(value) & 255u) << (i * 8);
        if constexpr (Affine) sum += value;
    }
    if constexpr (Affine) {
        #pragma unroll
        for (int bit = 4; bit; bit >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, bit);
    }
    const float scale = maximum > 0.0f ? 1.0f / inverse : 0.0f;
    uint32_t metadata = __float_as_uint(scale);
    if constexpr (Affine) {
        const __half2_raw pair = __floats2half2_rn(scale, scale * sum);
        metadata = uint32_t(pair.x) | (uint32_t(pair.y) << 16);
    }

    // The ordinary activation pack fills unused token columns from row zero.
    const int channel = Straight ? lane : 2 * (lane & 3) + (lane >> 2);
    int column = token;
    do {
        const int panel = column >> 3;
        auto * tile = packed + (Paired ? 2 * block : panel * (width / 256) + block) * activation_words;
        const int index = 64 * group + 8 * (column & 7) + channel;
        const int meta = 512 + 8 * group + (column & 7);
        const int packed_index = Paired ? 4 * (index >> 1) + 2 * panel + (index & 1) : index;
        const int scale_index = Paired ? 4 * (meta >> 1) + 2 * panel + (meta & 1) : meta;
        tile[packed_index] = bytes;
        if (lane == 0) tile[scale_index] = metadata;
        if (token != 0) break;
        column = (column == 0 ? tokens : column + 1);
    } while (column < (Paired ? 16 : 8));
}

template<int Kind = 0, bool Paired = false>
static __global__ void __launch_bounds__(1024) norm_pair(
        const float4 * x, const float4 * w, const float4 * residual, const float4 * w2,
        float4 * sum, float4 * next, float eps, float eps2, int cols, uint32_t * packed = nullptr) {
    constexpr int vecs = width / 4;
    const int lane=threadIdx.x;
    const int offset=blockIdx.x*vecs;
    float4 v[2];
    __shared__ float reduction[64];
    float ss=0.f;
    #pragma unroll
    for (int k=0;k<2;k++) {
        const int j=lane+1024*k;
        if (j<vecs) {
            v[k]=x[offset+j];
            ss+=contribution(v[k]);
        }
    }
    ss=block_reduce<block_reduce_method::SUM,1024>(ss,reduction);
    const float scale=rsqrtf(ss/cols+eps);
    float rr=0.f;
    #pragma unroll
    for (int k=0;k<2;k++) {
        const int j=lane+1024*k;
        if (j<vecs) {
            const float4 m=w[j],a=residual[offset+j];
            float4 r=make_float4(scale*v[k].x,scale*v[k].y,scale*v[k].z,scale*v[k].w);
            r.x*=m.x; r.y*=m.y; r.z*=m.z; r.w*=m.w;
            r.x+=a.x; r.y+=a.y; r.z+=a.z; r.w+=a.w;
            sum[offset+j]=r;
            v[k]=r;
            rr+=contribution(r);
        }
    }
    rr=block_reduce<block_reduce_method::SUM,1024>(rr,reduction+32);
    const float scale2=rsqrtf(rr/cols+eps2);
    #pragma unroll
    for (int k=0;k<2;k++) {
        const int j=lane+1024*k;
        if (j<vecs) {
            const float4 m=w2[j];
            const float4 normalized = make_float4((scale2*v[k].x)*m.x,(scale2*v[k].y)*m.y,
                                                  (scale2*v[k].z)*m.z,(scale2*v[k].w)*m.w);
            next[offset+j] = normalized;
            if constexpr (Kind != 0) {
                store_activation<Kind == 4, Kind == 7, Paired>(normalized, packed, j, blockIdx.x, gridDim.x);
            }
        }
    }
}

inline size_t packed_words(int tokens) {
    return size_t(tokens <= 8 ? 1 : 2) * (width / 256) * activation_words;
}

} // namespace muse38kn::cross_layer
