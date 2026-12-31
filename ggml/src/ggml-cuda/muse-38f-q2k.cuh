#pragma once
#include "muse-38f-decode.cuh"

namespace muse_38f::dense {

// Q2_K uses one activation scale per 64 elements and a correction per 16.
// Match MMQ's D2S6 precision, but put its int8 values directly in MMA lane
// order, including real zeros for the final short panel. One warp owns 128
// elements, so no CTA-wide synchronization or padding read is needed.
static __global__ void pack_q2k(const float4 * __restrict__ x, int4 * __restrict__ act, int K, int N) {
    const int token = blockIdx.x;
    const int k = blockIdx.y;
    const int lane = threadIdx.x % 32;
    const int i = threadIdx.x * 4;
    const int half_index = threadIdx.x / 32;
    const int sub = i / 32;
    const int slot = token % 8;
    int4 * panel = act + (k*((N+7)/8) + token/8)*MMQ_FEW_Q8_1_INT4;
    const float4 v = token < N ? x[token*(K/4) + k*64 + threadIdx.x] : make_float4(0,0,0,0);
    float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int delta = 8; delta > 0; delta >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
    }
    const float inv = maximum > 0.0f ? 127.0f/maximum : 0.0f;
    const float d = maximum > 0.0f ? 1.0f/inv : 0.0f;
    const char4 q = make_char4(roundf(v.x*inv), roundf(v.y*inv), roundf(v.z*inv), roundf(v.w*inv));
    int sum = int(q.x) + int(q.y) + int(q.z) + int(q.w);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);

    auto * target = reinterpret_cast<char4 *>(panel + 32*(sub/2) + 4*slot + (lane%4));
    target[2*(sub%2) + (i%32)/16] = q;
    // One int4 record per token and half: two scales and six correction sums.
    half * meta = reinterpret_cast<half *>(panel + 128 + 4*(slot/2) + 2*half_index + slot%2);
    if (lane % 16 == 0) meta[lane/16] = __float2half(d);
    if (lane % 4 == 0 && lane < 24) meta[2 + lane/4] = __float2half(d*float(sum));
}

#if defined(CP_ASYNC_AVAILABLE)
static __device__ __forceinline__ float2 unpack_pair(int bits) {
    return __half22float2(__half2(__half2_raw{uint16_t(bits), uint16_t(unsigned(bits) >> 16)}));
}

static __device__ __forceinline__ float2 factor(const block_q2_K * p, int i) {
    const unsigned sc = p->scales[i];
    return __half22float2(__hmul2(p->dm, make_half2(sc & 15, sc >> 4)));
}

template<int Panels>
static __device__ __forceinline__ void accumulate_q2k(
        const block_q2_K * a, const block_q2_K * b, const int4 * act, float (&sum)[Panels][4]) {
    const int t = threadIdx.x % 4;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int lanes = 8*h + t;
        const unsigned a0 = get_int_b4(a->qs, lanes);
        const unsigned a1 = get_int_b4(a->qs, lanes+4);
        const unsigned b0 = get_int_b4(b->qs, lanes);
        const unsigned b1 = get_int_b4(b->qs, lanes+4);
        float2 multipliers[2][8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            multipliers[0][i] = factor(a, 8*h + i);
            multipliers[1][i] = factor(b, 8*h + i);
        }
        #pragma unroll
        for (int g = 0; g < Panels; ++g) {
            const int4 * panel = act + g*MMQ_FEW_Q8_1_INT4;
            const int4 meta[2] = {panel[128 + 4*t + 2*h], panel[129 + 4*t + 2*h]};
            const float2 scale[2] = {unpack_pair(meta[0].x), unpack_pair(meta[1].x)};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 values = panel[32*(h*2+j/2) + (threadIdx.x & 31)];
                const int x0 = j%2 == 0 ? values.x : values.z;
                const int x1 = j%2 == 0 ? values.y : values.w;
                constexpr unsigned mask = 0x03030303u;
                const result c0 = dot16((a0 >> (2*j)) & mask, (b0 >> (2*j)) & mask, x0);
                const result c1 = dot16((a1 >> (2*j)) & mask, (b1 >> (2*j)) & mask, x1);
                result ones0, ones1;
                if (j == 3) {
                    ones0 = dot16(0x01010101, 0x01010101, x0);
                    ones1 = dot16(0x01010101, 0x01010101, x1);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 m0 = multipliers[i/2][2*j], m1 = multipliers[i/2][2*j+1];
                    float v = c0.x[i]*m0.x + c1.x[i]*m1.x;
                    // Only the first six sums of 16 are stored per 128 values.
                    if (j == 3) v -= ones0.x[i]*m0.y + ones1.x[i]*m1.y;
                    sum[g][i] += v * (j < 2 ? scale[i%2].x : scale[i%2].y);
                }
            }
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int4 record = meta[i%2];
                    const float2 s = unpack_pair(j == 0 ? record.y : j == 1 ? record.z : record.w);
                    sum[g][i] -= multipliers[i/2][2*j  ].y * s.x;
                    sum[g][i] -= multipliers[i/2][2*j+1].y * s.y;
                }
            }
        }
    }
}
#endif
} // namespace muse_38f::dense
