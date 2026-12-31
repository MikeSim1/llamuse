#pragma once
#include "muse-38f-iq3.cuh"
#include "muse-38kn-iq3.cuh"
#include "muse-38f-iq2.cuh"
#include "muse-38f-prefill.cuh"

#include <cassert>

namespace muse_38f {

template<bool Wide, bool XX>
inline void pack_panels(const float * x, const float * up, uint32_t * dst, uint32_t * alt,
                        int K, int n, int stride, bool sigmoid, cudaStream_t stream) {
    const dim3 grid(Wide ? 16 : 8, K/256);
    if constexpr (!XX) {
        if (alt) {
            muse_iq::act<float, false, false, false, false, true, Wide><<<grid, 64, 0, stream>>>(
                x, dst, K, n, stride, nullptr, alt);
            return;
        }
    }
    if (sigmoid) {
        muse_iq::act<float, false, XX, true, true, false, Wide><<<grid, 64, 0, stream>>>(
                x, dst, K, n, stride, up);
    } else if (up) {
        muse_iq::act<float, false, XX, true, false, false, Wide><<<grid, 64, 0, stream>>>(
                x, dst, K, n, stride, up);
    } else {
        muse_iq::act<float, false, XX, false, false, false, Wide><<<grid, 64, 0, stream>>>(
                x, dst, K, n, stride);
    }
}

inline void pack(const float * x, const float * up, uint32_t * dst, uint32_t * alternate,
                 int K, int n, int stride, bool xx, bool sigmoid, cudaStream_t stream) {
    assert(n >= 2 && n <= 16 && (!alternate || (!up && !xx)) && (!sigmoid || up));
    if (n <= 8) {
        if (xx) pack_panels<false, true>(x, up, dst, alternate, K, n, stride, sigmoid, stream);
        else    pack_panels<false, false>(x, up, dst, alternate, K, n, stride, sigmoid, stream);
    } else {
        if (xx) pack_panels<true, true>(x, up, dst, alternate, K, n, stride, sigmoid, stream);
        else    pack_panels<true, false>(x, up, dst, alternate, K, n, stride, sigmoid, stream);
    }
}

template<int Kind, int W, int NB>
__global__ void __launch_bounds__(W*32, (W == 1 ? 16 : W == 2 ? 10 : 5)) projection(
        const uint32_t * w, const uint32_t * x, float * y, int K, int n, int os) {
    if constexpr (Kind == 5) {
        iq2_tile<W, NB>(w, x, y, K, n, os, blockIdx.x);
    } else {
        iq3_tile<Kind, W, NB>(w, x, y, K, n, os, blockIdx.x);
    }
}

// Preserve the original K partition, including IQ2_S shapes that were
// evaluated by two independent one-warp groups for the 16-token case.
template<int Kind, int NB>
inline void launch_project(const uint32_t * w, const uint32_t * x, float * y, int K, int M,
                           int n, int os, cudaStream_t stream) {
    if constexpr (Kind == 5) {
        if (K == 4096 || (NB == 2 && M != 4096)) {
            projection<Kind, 1, NB><<<M/16, 32, 0, stream>>>(w, x, y, K, n, os);
            return;
        }
    }
    if (M == 19968) {
        projection<Kind, 2, NB><<<M/16, 64, 0, stream>>>(w, x, y, K, n, os);
    } else {
        projection<Kind, 4, NB><<<M/16, 128, 0, stream>>>(w, x, y, K, n, os);
    }
}

template<int NB>
inline void project_panels(int kind, const uint32_t * w, const uint32_t * x, float * y, int K,
                           int M, int n, int os, cudaStream_t stream) {
    switch (kind) {
        case 3: launch_project<3, NB>(w, x, y, K, M, n, os, stream); break;
        case 5: launch_project<5, NB>(w, x, y, K, M, n, os, stream); break;
        case 7: launch_project<7, NB>(w, x, y, K, M, n, os, stream); break;
        default: assert(false);
    }
}

inline void project(int kind, const uint32_t * w, const uint32_t * x, float * y, int K, int M,
                    int n, int os, cudaStream_t stream) {
    if (n <= 8) project_panels<1>(kind, w, x, y, K, M, n, os, stream);
    else        project_panels<2>(kind, w, x, y, K, M, n, os, stream);
}

constexpr int gate_tiles = 19968/16;

template<int NB, bool AsyncXX = false>
__device__ __forceinline__ void packed_ffn_tile(int kind, const uint32_t * w, const uint32_t * x,
                                                float * y, int n, unsigned tile) {
    if (kind == 5) {
        if constexpr (NB == 2) {
            // IQ2_S uses one warp per tile at this width. Assign the
            // other warp its own row tile, even for mixed-type pairs.
            static_assert(gate_tiles % 2 == 0);
            iq2_tile<1, 2>(w, x, y, 6656, n, 19968, 2*tile + (threadIdx.x >> 5));
        } else {
            iq2_tile<2, 1>(w, x, y, 6656, n, 19968, tile);
        }
    } else if (kind == 3) {
        iq3_tile<3, 2, NB>(w, x, y, 6656, n, 19968, tile);
    } else if constexpr (AsyncXX) {
        muse38kn::iq3::project_tile<2, NB>(w, x, y, 6656, n, 19968, tile);
    } else {
        iq3_tile<7, 2, NB>(w, x, y, 6656, n, 19968, tile);
    }
}

template<int NB, bool AsyncXX = false>
__global__ void __launch_bounds__(64, (NB == 2 ? 8 : 10)) paired_projection(
        int kind0, int kind1, const uint32_t * w0, const uint32_t * w1,
        const uint32_t * x0, const uint32_t * x1, float * y0, float * y1, int n, int split) {
    const bool first = blockIdx.x < unsigned(split);
    packed_ffn_tile<NB, AsyncXX>(first ? kind0 : kind1, first ? w0 : w1, first ? x0 : x1,
                        first ? y0 : y1, n, first ? blockIdx.x : blockIdx.x - split);
}

template<bool AsyncXX>
inline void launch_pair(int kind0, int kind1, const uint32_t * w0, const uint32_t * w1,
                        const uint32_t * x0, const uint32_t * x1, float * y0, float * y1,
                        int n, cudaStream_t stream) {
    if (n <= 8) {
        paired_projection<1, AsyncXX><<<2*gate_tiles, 64, 0, stream>>>(
            kind0, kind1, w0, w1, x0, x1, y0, y1, n, gate_tiles);
    } else {
        const int split = kind0 == 5 ? gate_tiles/2 : gate_tiles;
        const int count = split + (kind1 == 5 ? gate_tiles/2 : gate_tiles);
        paired_projection<2, AsyncXX><<<count, 64, 0, stream>>>(
            kind0, kind1, w0, w1, x0, x1, y0, y1, n, split);
    }
}

inline void pair(int kind0, int kind1, const uint32_t * w0, const uint32_t * w1,
                 const uint32_t * x0, const uint32_t * x1, float * y0, float * y1,
                 int n, cudaStream_t stream, bool async_xx = false) {
    if (async_xx) {
        launch_pair<true>(kind0, kind1, w0, w1, x0, x1, y0, y1, n, stream);
    } else {
        launch_pair<false>(kind0, kind1, w0, w1, x0, x1, y0, y1, n, stream);
    }
}

} // namespace muse_38f
