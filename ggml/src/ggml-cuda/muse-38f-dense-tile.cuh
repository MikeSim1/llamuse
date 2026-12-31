#pragma once
#include "cp-async.cuh"
#include "muse-38f-dispatch.cuh"
#include "muse-38f-q2k.cuh"

namespace muse_38f::dense {

// Keep the boundaries used by 38d's 128-row Stream-K tiles. Each warp owns
// sixteen complete rows. When a reference tile was split, the warp combines
// its two pieces locally, avoiding the global fixup buffer and second launch.
struct schedule {
    int tiles;
    int blocks;
};

static inline bool plan(int m, int nsm, schedule & sched) {
    if (nsm <= 0 || (m%32) != 0) return false;
    const int tiles = (m + 127)/128;
    const int slots = nsm*((tiles+nsm-1)/nsm);
    const int blocks = (100*tiles/slots >= 90) ? tiles : nsm;
    // More than two pieces per row would need a different reduction.
    if (blocks > tiles) return false;
    sched = {tiles, tiles%blocks == 0 ? 0 : blocks};
    return true;
}

template<ggml_type T>
struct staging {
    using block = typename layout<T>::block;
    static constexpr int per_unit = T == GGML_TYPE_Q2_0 ? 4 : 1;
    static constexpr int unit_size = sizeof(block)*per_unit;
    // Pair adjacent 256-value units for the formats with 2-byte block alignment.
    static constexpr int units = unit_size % 4 ? 2 : 1;
    static constexpr int bytes = units * unit_size;
    static constexpr int width = bytes % 8 ? 4 : 8;
    // Skew two 8-byte-copy formats so the eight row fragments start on
    // distinct groups of four shared-memory banks.
    static constexpr int tuned_pitch = bytes % 16 == 8 ? bytes + 8 : bytes;
    static constexpr int cols = bytes/width;
    static constexpr int loads = (cols*16 + 31)/32;
    static constexpr int groups = (loads+15)/16;
    static_assert(bytes%width == 0 && groups <= 2);
};

#if defined(CP_ASYNC_AVAILABLE)
template<ggml_type T>
static __device__ __forceinline__ void stage(unsigned sm, const char * w, int stride) {
    using S = staging<T>;
    // Q3_K needs 28 cp.async instructions. Emitting every source address
    // at once competes with the MMA accumulators for the register file.
    #pragma unroll (S::loads > 20 ? 4 : S::loads)
    for (int i = 0; i < S::loads; ++i) {
        const int index = i*32 + (threadIdx.x & 31);
        if (index < S::cols*16) {
            const char * src = w + (index/S::cols)*stride + (index%S::cols)*S::width;
            const unsigned dst = sm + index*S::width;
            asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" ::
                         "r"(dst), "l"(src), "n"(S::width) : "memory");
        }
        if ((i+1)%16 == 0 || i+1 == S::loads) cp_async_commit_group();
    }
}
template<ggml_type T, int Count>
static __device__ __forceinline__ void stage_group(unsigned & sm, const char * weights,
                                                  int & offset, int & row, int & column, int stride) {
    using S = staging<T>;
    constexpr int unroll = S::loads > 20 ? 2 : S::loads > 12 ? 4 : S::loads;
    #pragma unroll (Count < unroll ? Count : unroll)
    for (int i = 0; i < Count; ++i) {
        if (row < 16) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" ::
                         "r"(sm), "l"(weights + offset), "n"(S::width) : "memory");
        }
        column += 32 % S::cols;
        const int advance = int(column >= S::cols);
        column -= advance*S::cols;
        const int next_row = 32/S::cols + advance;
        const int next_col_bytes = (32 % S::cols - advance*S::cols)*S::width;
        row += next_row;
        offset += next_row*stride + next_col_bytes;
        sm += next_row*S::tuned_pitch + next_col_bytes;
    }
    cp_async_commit_group();
}

template<ggml_type T>
static __device__ __forceinline__ void stage_scheduled(unsigned sm, const char * w, int stride) {
    using S = staging<T>;
    const int lane = threadIdx.x & 31;
    int row = lane / S::cols;
    int column = lane % S::cols;
    int offset = row*stride + column*S::width;
    sm += row*S::tuned_pitch + column*S::width;
    stage_group<T, (S::loads <= 16 ? S::loads : 16)>(sm, w, offset, row, column, stride);
    if constexpr (S::loads > 16) {
        stage_group<T, S::loads - 16>(sm, w, offset, row, column, stride);
    }
}

template<ggml_type T, bool Staged>
static __device__ __forceinline__ void stage_native(unsigned sm, const char * w) {
    // One load covers four times the data of the scattered canonical path.
    constexpr int segments = 16*staging<T>::bytes/16;
    static_assert((16*staging<T>::bytes) % 16 == 0);
    const int lane = threadIdx.x & 31;
    constexpr int loads = (segments+31)/32;
    #pragma unroll (Staged && loads > 4 ? 4 : loads)
    for (int i = 0; i < loads; ++i) {
        const int index = i*32 + lane;
        if (index < segments) {
            cp_async_cg_16<Staged ? 128 : 0>(sm + 16*index, w + 16*index);
        }
    }
    cp_async_commit_group();
}

template<ggml_type T, bool Staged, bool Native>
static __device__ __forceinline__ void stage_selected(unsigned sm, const char * src, int stride) {
    if constexpr (Native) {
        stage_native<T, Staged>(sm, src);
    } else if constexpr (Staged) {
        stage_scheduled<T>(sm, src, stride);
    } else {
        stage<T>(sm, src, stride);
    }
}
#endif

struct store_logits {
    __device__ __forceinline__ void operator()(float * dst, int col, int m, int row, float value) const {
        dst[col*m + row] = value;
    }
    __device__ __forceinline__ void finish() const {}
};

// Each warp reads one ring and reuses its K32 fragments for Panels groups
// of eight tokens. The same primitive serves standalone and paired FFN nodes.
template<ggml_type T, int Panels, bool Register = false, typename Output = store_logits,
         bool Staged = false, bool Native = false, bool Vector = false>
static __device__ __forceinline__ void project_tile(
        const char * __restrict__ weights, const int4 * __restrict__ activation,
        float * __restrict__ dst, int K, int M, int n, schedule sched,
        int row, int panel, char * ring, Output out = {}) {
#if defined(CP_ASYNC_AVAILABLE)
    using S = staging<T>;
    using block = typename S::block;
    constexpr int pitch = Staged && !Native ? S::tuned_pitch : S::bytes;
    constexpr int stage_bytes = 16*pitch;
    const int lane = threadIdx.x & 31;
    const int panel_stride = Panels <= 2 ? Panels : n/8;
    const int unit_count = K/256;
    const int stride = unit_count*S::unit_size;
    const char * base = weights + size_t(row)*stride;
    static_assert(!Register || (T == GGML_TYPE_IQ2_XS && !Native));
    int cut = -1;
    if (sched.blocks) {
        const int tile = row / 128;
        const int next = (tile*sched.blocks)/sched.tiles + 1;
        const int split = (next*sched.tiles*unit_count)/sched.blocks - tile*unit_count;
        if (split > 0 && split < unit_count) cut = split;
    }
    float sum[Panels][4] = {};
    float prefix[Panels][4] = {};
    unsigned sm = 0;
    if constexpr (!Register) {
        sm = ggml_cuda_cvta_generic_to_shared(ring);
        stage_selected<T, Staged, Native>(sm, base, stride);
    }
    #pragma unroll 1
    for (int k = 0; k < unit_count; k += S::units) {
        const int slot = (k/S::units) & 1;
        if constexpr (!Register) {
            if (k + S::units < unit_count) {
                constexpr int advance = Native ? stage_bytes : S::bytes;
                stage_selected<T, Staged, Native>(sm + (1-slot)*stage_bytes, base + (k/S::units + 1)*advance, stride);
                cp_async_wait_group<Native ? 1 : S::groups>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncwarp();
        }
        #pragma unroll 1
        for (int u = 0; u < S::units; ++u) {
            const int current = k + u;
            if (current == cut) {
                #pragma unroll
                for (int g = 0; g < Panels; ++g) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        prefix[g][i] = sum[g][i];
                        sum[g][i] = 0;
                    }
                }
            }
            const block * a;
            const block * b;
            if constexpr (Register) {
                const char * data = base + (lane/4)*stride + current*S::unit_size;
                a = reinterpret_cast<const block *>(data);
                b = reinterpret_cast<const block *>(data + 8*stride);
            } else {
                const char * data = ring + slot*stage_bytes + (lane/4)*pitch + u*S::unit_size;
                a = reinterpret_cast<const block *>(data);
                b = reinterpret_cast<const block *>(data + 8*pitch);
            }
            const int4 * act = activation + (current*panel_stride + panel)*MMQ_FEW_Q8_1_INT4;
            if constexpr (T == GGML_TYPE_Q2_K) {
                accumulate_q2k<Panels>(a, b, act, sum);
            } else {
                accumulate<T, Panels, Register, Vector>(a, b, act, sum);
            }
        }
        if constexpr (!Register) {
            __syncwarp();
        }
    }
    #pragma unroll
    for (int g = 0; g < Panels; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = (panel + g)*8 + 2*(lane%4) + i%2;
            if (col < n) {
                const int line = row + lane/4 + 8*(i/2);
                out(dst, col, M, line, cut > 0 ? sum[g][i] + prefix[g][i] : sum[g][i]);
            }
        }
    }
    out.finish();
#else
    GGML_UNUSED_VARS(weights, activation, dst, K, M, n, sched, row, panel, ring, out);
    NO_DEVICE_CODE;
#endif
}
} // namespace muse_38f::dense
