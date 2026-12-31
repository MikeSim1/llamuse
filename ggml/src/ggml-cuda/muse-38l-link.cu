#include "muse-38l-link.cuh"

#include <cstdint>

namespace muse38l {
namespace {

constexpr int threads = 64;
constexpr int lanes = 4;
constexpr int ctas = 32;
constexpr int signed_max = 126;
constexpr uint32_t nan_code = 128;
constexpr uint32_t pos_inf_code = 127;
constexpr uint32_t neg_inf_code = 129;

struct packet {
    uint32_t code[threads];
    float max_abs;
};
static_assert(sizeof(packet) == 260, "Q8 packet layout");
static_assert(link_block == threads * lanes, "Wire tile size");

__device__ uint32_t encode(float x, float max_abs, float multiplier) {
    if (isnan(x)) {
        return nan_code;
    }
    if (isinf(x)) {
        return x > 0 ? pos_inf_code : neg_inf_code;
    }
    if (max_abs == 0) {
        return 0;
    }
    const float scaled = multiplier ? x * multiplier : __fdiv_rn(x, max_abs) * signed_max;
    const int code = __float2int_rn(scaled);
    return uint32_t(max(-signed_max, min(signed_max, code))) & 255u;
}

__device__ float decode(uint32_t code, float max_abs) {
    if (code == nan_code) {
        return __int_as_float(0x7fc00000);
    }
    if (code == pos_inf_code) {
        return __int_as_float(0x7f800000);
    }
    if (code == neg_inf_code) {
        return __uint_as_float(0xff800000);
    }
    const int signed_code = int(code) - (code >= 128 ? 256 : 0);
    return (float(signed_code) / signed_max) * max_abs;
}

__device__ float finite_magnitude(float x) {
    return isfinite(x) ? fabsf(x) : 0.f;
}

__device__ float warp_max(float x) {
    for (int step = 16; step != 0; step /= 2) {
        x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, step));
    }
    return x;
}

__global__ void send_q8(const float4 * src, packet * wire, int tiles) {
    __shared__ float warp_abs[2];
    const int t = threadIdx.x;
    // Reusing a CTA across tiles bounds the number of resident workers.
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const float4 x = src[tile * threads + t];
        float max_abs = fmaxf(fmaxf(finite_magnitude(x.x), finite_magnitude(x.y)),
                             fmaxf(finite_magnitude(x.z), finite_magnitude(x.w)));
        max_abs = warp_max(max_abs);
        if (t % 32 == 0) {
            warp_abs[t / 32] = max_abs;
        }
        __syncthreads();
        max_abs = fmaxf(warp_abs[0], warp_abs[1]);
        // The normal range shares one reciprocal per thread. Extreme magnitudes use division.
        const float multiplier = max_abs >= 1e-30f && max_abs <= 1e30f ? __fdividef(float(signed_max), max_abs) : 0.f;
        wire[tile].code[t] = encode(x.x, max_abs, multiplier) | (encode(x.y, max_abs, multiplier) << 8) |
                            (encode(x.z, max_abs, multiplier) << 16) | (encode(x.w, max_abs, multiplier) << 24);
        if (t == 0) {
            wire[tile].max_abs = max_abs;
        }
        __syncthreads();
    }
    __threadfence_system();
}

template<bool Add>
__global__ void receive_q8(const packet * wire, float4 * dst, int tiles) {
    const int t = threadIdx.x;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const uint32_t code = __ldcv(&wire[tile].code[t]);
        const float max_abs = __ldcv(&wire[tile].max_abs);
        float4 x = make_float4(decode(code & 255u, max_abs), decode((code >> 8) & 255u, max_abs),
                               decode((code >> 16) & 255u, max_abs), decode(code >> 24, max_abs));
        const int i = tile * threads + t;
        if constexpr (Add) {
            const float4 y = dst[i];
            x.x += y.x;
            x.y += y.y;
            x.z += y.z;
            x.w += y.w;
        }
        dst[i] = x;
    }
}

template<bool Add, bool Publish>
__global__ void move_raw(const float4 * src, float4 * dst, int tiles) {
    const int t = threadIdx.x;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int i = tile * threads + t;
        float4 x = Publish ? src[i] : __ldcv(&src[i]);
        if constexpr (Add) {
            const float4 y = dst[i];
            x.x += y.x;
            x.y += y.y;
            x.z += y.z;
            x.w += y.w;
        }
        dst[i] = x;
    }
    if constexpr (Publish) {
        __threadfence_system();
    }
}

bool valid(const void * a, const void * b, int n) {
    return wire_bytes(n, false) && a && b && a != b &&
            ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0;
}

int blocks(int tiles, bool persist) {
    return persist && tiles > ctas ? ctas : tiles;
}

} // namespace

std::size_t wire_bytes(int n, bool quant) {
    if (n <= 0 || n % link_block != 0) {
        return 0;
    }
    return std::size_t(n / link_block) * (quant ? sizeof(packet) : sizeof(float) * link_block);
}

cudaError_t send(cudaStream_t stream, const float * src, void * mapped, int n, bool quant, bool persist) {
    if (!valid(src, mapped, n)) {
        return cudaErrorInvalidValue;
    }
    const int tiles = n / link_block;
    const int grid = blocks(tiles, persist);
    const auto * in = reinterpret_cast<const float4 *>(src);
    if (quant) {
        send_q8<<<grid, threads, 0, stream>>>(in, static_cast<packet *>(mapped), tiles);
    } else {
        move_raw<false, true><<<grid, threads, 0, stream>>>(in, static_cast<float4 *>(mapped), tiles);
    }
    return cudaPeekAtLastError();
}

cudaError_t receive(cudaStream_t stream, const void * mapped, float * dst, int n, bool quant, bool persist, bool add) {
    if (!valid(mapped, dst, n)) {
        return cudaErrorInvalidValue;
    }
    const int tiles = n / link_block;
    const int grid = blocks(tiles, persist);
    auto * out = reinterpret_cast<float4 *>(dst);
    if (quant && add) {
        receive_q8<true><<<grid, threads, 0, stream>>>(static_cast<const packet *>(mapped), out, tiles);
    } else if (quant) {
        receive_q8<false><<<grid, threads, 0, stream>>>(static_cast<const packet *>(mapped), out, tiles);
    } else if (add) {
        move_raw<true, false><<<grid, threads, 0, stream>>>(static_cast<const float4 *>(mapped), out, tiles);
    } else {
        move_raw<false, false><<<grid, threads, 0, stream>>>(static_cast<const float4 *>(mapped), out, tiles);
    }
    return cudaPeekAtLastError();
}

} // namespace muse38l

