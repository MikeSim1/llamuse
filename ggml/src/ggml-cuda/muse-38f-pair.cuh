#pragma once

#include "mmq.cuh"
#include "quantize.cuh"
#include "muse-38f-dense-tile.cuh"
#include "muse-38f-iq1m.cuh"
#include "muse-38f-pair-pack.cuh"
#include "muse-38f-pair-q3.cuh"
#include "muse-38f-prefill-iq1m.cuh"
#include "muse-38f-prefill-iq2.cuh"
#include "muse-38f.cuh"
#include "muse-38kn-weight.cuh"
#include "muse-38kn-iq3-dispatch.cuh"

namespace muse_38f::ffn {

constexpr int K = pair_inputs;
constexpr int M = 19968;

struct operand {
    const void * weights;
    const void * act;
    float * dst;
    ggml_type type;
    int kind;

    __host__ __device__ bool native() const { return kind == muse38kn_weight::mode_id; }
    __host__ __device__ bool packed() const { return kind != 0 && !native(); }
};

struct paired {
    operand left, right;
    int n;
    int split;
};

// The 156 MMQ tiles fit in six waves at 28 SMs. The reference assigns
// one whole K reduction to each tile. Neither half needs a fixup pass.
template<ggml_type T, int Panels>
static __device__ __forceinline__ void canonical_tile(operand op, int n, int tile,
                                                     int warp, int warps, char * scratch) {
    constexpr int bytes = 32*dense::staging<T>::bytes;
    const auto * w = static_cast<const char *>(op.weights);
    const auto * a = static_cast<const int4 *>(op.act);
    const int row = 16*(tile*warps + warp);
    // Native and canonical tensors can appear in either half of the pair.
    if (op.native()) {
        dense::project_tile<T, Panels, false, dense::store_logits, false, true>(
            w, a, op.dst, K, M, n, {0,0}, row, blockIdx.y*Panels, scratch + warp*bytes);
    } else {
        dense::project_tile<T, Panels>(
            w, a, op.dst, K, M, n, {0,0}, row, blockIdx.y*Panels, scratch + warp*bytes);
    }
}

template<int Panels, bool AsyncXX = false>
static __device__ __forceinline__ void packed_tile(operand op, int n, int tile, char * scratch) {
    const auto * w = static_cast<const uint32_t *>(op.weights);
    const auto * x = static_cast<const uint32_t *>(op.act);
    if constexpr (Panels <= 2) {
        packed_ffn_tile<Panels, AsyncXX>(op.kind, w, x, op.dst, n, tile);
    } else {
        // One CTA serves exactly one type. Overlay both packed layouts
        // on the same dynamic shared memory as the canonical staging ring.
        auto * codes = reinterpret_cast<prefill_iq2_codes *>(scratch);
        if (op.kind == 5) {
            prefill_iq2_tile(w, x, op.dst, K, n, M, tile, blockIdx.y, codes);
        } else if (op.kind == 3) {
            prefill_iq3_tile<false>(w, x, op.dst, K, n, M, tile, blockIdx.y, codes[0]);
        } else {
            prefill_iq3_tile<true>(w, x, op.dst, K, n, M, tile, blockIdx.y, codes[0]);
        }
    }
}

// Concatenate the two CTA ranges. Each CTA executes a uniform branch.
// Packed tiles and canonical tiles can have different row counts and
// activation strides, without a second GEMM launch or a weight conversion.
template<int Panels, bool Packed, bool Canonical, bool AsyncXX = false>
static __global__ void __launch_bounds__(64, Canonical && Panels > 1 ? 4 : 6) project(paired pair) {
#if defined(CP_ASYNC_AVAILABLE)
    extern __shared__ __align__(16) char work[];
    const bool left = int(blockIdx.x) < pair.split;
    const operand op = left ? pair.left : pair.right;
    const int tile = left ? int(blockIdx.x) : int(blockIdx.x) - pair.split;
    if constexpr (Packed) {
        if (!Canonical || op.packed()) {
            packed_tile<Panels, AsyncXX>(op, pair.n, tile, work);
            return;
        }
    }
    if constexpr (Canonical) {
        const int warp = threadIdx.x >> 5;
        if constexpr (Panels <= 2) {
            if (op.type == GGML_TYPE_Q3_K && pair.n >= 3) {
                pair_q3_tile<Panels>(op.weights, static_cast<const int4 *>(op.act), op.dst, pair.n, tile, op.native());
                return;
            }
        }
        switch (op.type) {
            case GGML_TYPE_IQ1_S:   canonical_tile<GGML_TYPE_IQ1_S,   Panels>(op,pair.n,tile,warp,2,work); break;
            case GGML_TYPE_IQ2_XS:  canonical_tile<GGML_TYPE_IQ2_XS,  Panels>(op,pair.n,tile,warp,2,work); break;
            case GGML_TYPE_IQ2_XXS: canonical_tile<GGML_TYPE_IQ2_XXS, Panels>(op,pair.n,tile,warp,2,work); break;
            case GGML_TYPE_Q2_0:    canonical_tile<GGML_TYPE_Q2_0,    Panels>(op,pair.n,tile,warp,2,work); break;
            case GGML_TYPE_Q2_K:    canonical_tile<GGML_TYPE_Q2_K,    Panels>(op,pair.n,tile,warp,2,work); break;
            case GGML_TYPE_Q3_K:    canonical_tile<GGML_TYPE_Q3_K,    Panels>(op,pair.n,tile,warp,2,work); break;
            default: NO_DEVICE_CODE;
        }
    }
#else
    GGML_UNUSED(pair);
    NO_DEVICE_CODE;
#endif
}

// IQ1_M is paired with Q3_K in all three layers. It has three distinct
// arithmetic regimes. Match both the MMVQ and cuBLAS partitions without
// adding their shared-memory and register requirements to other pairs.
template<int Width>
constexpr int iq1m_warps = Width <= 4 ? 4 : Width == 16 ? 3 : 2;

template<int Width>
static __global__ void __launch_bounds__(32*iq1m_warps<Width>, Width == 64 ? 4 : 12/iq1m_warps<Width>) iq1m_q3(paired pair) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int warps = iq1m_warps<Width>;
    if (int(blockIdx.x) < pair.split) {
        const auto * w = static_cast<const block_iq1_m *>(pair.left.weights);
        const auto * x = pair.left.act;
        float * y = pair.left.dst;
        if constexpr (Width <= 8) {
            const int stride = pair.left.native() ? -(K/QK_K) : K/QK_K;
            iq1m_small_tile<Width>(w, static_cast<const block_q8_1 *>(x), y, stride, K/QK8_1, M, 2*blockIdx.x);
        } else if constexpr (Width <= 16) {
            iq1m_direct::matmul_tile<warps>(w, static_cast<const uint4 *>(x), y, M, pair.n, 16*blockIdx.x, pair.left.native());
        } else {
            __shared__ __align__(16) block_iq1_m ring[warps][2][16];
            iq1m_prefill::project<8>(w, static_cast<const uint2 *>(x), y, M, pair.n,
                16*(warps*blockIdx.x + threadIdx.y), blockIdx.y*8, ring[threadIdx.y], pair.left.native());
        }
    } else {
        const int tile = int(blockIdx.x) - pair.split;
        if constexpr (Width == 2 || Width >= 64) {
            extern __shared__ __align__(16) char work[];
            canonical_tile<GGML_TYPE_Q3_K, Width == 2 ? 1 : 8>(pair.right,pair.n,tile,threadIdx.y,warps,work);
        } else {
            pair_q3_tile<Width <= 8 ? 1 : 2, warps>(pair.right.weights,
                static_cast<const int4 *>(pair.right.act), pair.right.dst, pair.n, tile, pair.right.native());
        }
    }
#else
    GGML_UNUSED(pair);
    NO_DEVICE_CODE;
#endif
}

template<int Width>
inline void launch_iq1m(paired pair, cudaStream_t stream) {
    constexpr int warps = iq1m_warps<Width>;
    constexpr bool mmq = Width == 2 || Width >= 64;
    constexpr int count = gate_tiles / (mmq ? warps : 1);
    constexpr int bytes = mmq ? warps*32*dense::staging<GGML_TYPE_Q3_K>::bytes : 0;
    pair.split = Width <= 8 ? M/2 : Width <= 16 ? gate_tiles : gate_tiles/warps;
    const dim3 grid(pair.split + count, Width >= 64 ? pair.n/64 : 1);
    iq1m_q3<Width><<<grid, dim3(32,warps), bytes, stream>>>(pair);
}

inline void launch_iq1m(paired pair, cudaStream_t stream) {
    // All widths from 9 through 15 share the same two FP16 partitions.
    switch (pair.n) {
        case 2:  return launch_iq1m<2>(pair, stream);
        case 3:  return launch_iq1m<3>(pair, stream);
        case 4:  return launch_iq1m<4>(pair, stream);
        case 5:  return launch_iq1m<5>(pair, stream);
        case 6:  return launch_iq1m<6>(pair, stream);
        case 7:  return launch_iq1m<7>(pair, stream);
        case 8:  return launch_iq1m<8>(pair, stream);
        case 16: return launch_iq1m<16>(pair, stream);
        case 64: case 128: case 256: return launch_iq1m<64>(pair, stream);
        default: return launch_iq1m<15>(pair, stream);
    }
}

inline int tile_count(operand op, int n) {
    if (op.packed()) return op.kind == 5 && n > 8 && n <= 16 ? gate_tiles/2 : gate_tiles;
    if (op.type == GGML_TYPE_Q3_K && n >= 3 && n <= 16) return gate_tiles;
    return gate_tiles/2;
}

inline int scratch_bytes(operand op, int n) {
    if (op.packed()) return n <= 16 ? 0 : int(sizeof(prefill_iq2_codes))*(op.kind == 5 ? 2 : 1);
    if (op.type == GGML_TYPE_Q3_K && n >= 3 && n <= 16) return 0;
    switch (op.type) {
        case GGML_TYPE_IQ1_S:   return 64*dense::staging<GGML_TYPE_IQ1_S>::bytes;
        case GGML_TYPE_IQ2_XS:  return 64*dense::staging<GGML_TYPE_IQ2_XS>::bytes;
        case GGML_TYPE_IQ2_XXS: return 64*dense::staging<GGML_TYPE_IQ2_XXS>::bytes;
        case GGML_TYPE_Q2_0:    return 64*dense::staging<GGML_TYPE_Q2_0>::bytes;
        case GGML_TYPE_Q2_K:    return 64*dense::staging<GGML_TYPE_Q2_K>::bytes;
        case GGML_TYPE_Q3_K:    return 64*dense::staging<GGML_TYPE_Q3_K>::bytes;
        default: GGML_ABORT("unsupported canonical pair");
    }
}

template<int Panels, bool AsyncXX = false>
inline void launch(paired pair, cudaStream_t stream) {
    pair.split = tile_count(pair.left, pair.n);
    const dim3 grid(pair.split + tile_count(pair.right, pair.n), Panels == 8 ? pair.n/64 : 1);
    const int bytes = std::max(scratch_bytes(pair.left, pair.n), scratch_bytes(pair.right, pair.n));
    if constexpr (AsyncXX) {
        static_assert(Panels <= 2);
        project<Panels, true, true, true><<<grid, 64, bytes, stream>>>(pair);
        return;
    }
    if (pair.left.packed() && pair.right.packed()) {
        // Narrow packed pairs are handled by the original 38f verification path.
        if constexpr (Panels == 8) project<Panels,true,false><<<grid,64,bytes,stream>>>(pair);
    } else if (pair.left.packed() || pair.right.packed()) {
        project<Panels,true,true><<<grid,64,bytes,stream>>>(pair);
    } else {
        project<Panels,false,true><<<grid,64,bytes,stream>>>(pair);
    }
}

inline bool matches(int kind, ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:   return kind == 3;
        case GGML_TYPE_IQ2_S:   return kind == 5;
        case GGML_TYPE_IQ3_XXS: return kind == 7;
        default: return (kind == 0 || (kind == muse38kn_weight::mode_id && muse38kn_weight::supported_type(type))) &&
                        pair_activation_layout(type, 8) != pair_layout::invalid;
    }
}

inline bool siblings(const char * a, const char * b) {
    const char * gate = std::strstr(a, ".ffn_gate.weight");
    const char * up = std::strstr(b, ".ffn_up.weight");
    return gate && up && (gate-a) == (up-b) && !std::memcmp(a, b, gate-a);
}

inline bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t x = uintptr_t(a->data), y = uintptr_t(b->data);
    return x <= y ? y-x < ggml_nbytes(a) : x-y < ggml_nbytes(b);
}

inline bool run(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b, int ka, int kb) {
    const auto * x = a->src[1];
    const auto * wa = a->src[0];
    const auto * wb = b->src[0];
    if (!x || b->src[1] != x ||
        (x->ne[1] <= 16 && ka && kb && ka != muse38kn_weight::mode_id && kb != muse38kn_weight::mode_id) ||
        x->ne[0] != K || wa->ne[1] != M || wb->ne[1] != M ||
        !(a->flags & GGML_TENSOR_FLAG_COMPUTE) || !(b->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !matches(ka, wa->type) || !matches(kb, wb->type) ||
        muse38kn_weight::live(wa) != (ka == muse38kn_weight::mode_id) ||
        muse38kn_weight::live(wb) != (kb == muse38kn_weight::mode_id) ||
        !canonical(ctx, wa, x, a) || !canonical(ctx, wb, x, b) ||
        (uintptr_t(wa->data) | uintptr_t(wb->data)) & 15u ||
        (!siblings(wa->name, wb->name) && !siblings(wb->name, wa->name)) ||
        overlap(a,b) || overlap(x,a) || overlap(x,b) ||
        ggml_cuda_info().devices[0].nsm != 28) return false;
    const int n = int(x->ne[1]);
    if (!pair_activation_width(n)) return false;
    const bool iq1m = wa->type == GGML_TYPE_IQ1_M || wb->type == GGML_TYPE_IQ1_M;
    if (iq1m) {
        if (wa->type != GGML_TYPE_Q3_K && wb->type != GGML_TYPE_Q3_K) return false;
        // This hook runs before ggml_cuda_mul_mat_cublas selects the
        // accumulator. Leave explicit precision requests to that dispatcher.
        if (n > 8) {
            const auto prec = ggml_prec_get_acc(wa->type == GGML_TYPE_IQ1_M ? a : b);
            static const bool override_blas = std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") != nullptr;
            if (prec == GGML_PREC_F32 || prec == GGML_PREC_BF16 || override_blas ||
                ggml_cuda_info().devices[0].prefer_fp32_acc ||
                !iq1m_direct::compatible(ctx, ctx.cublas_handle())) return false;
        }
    }
    const pair_layout la = pair_activation_layout(wa->type, n), lb = pair_activation_layout(wb->type, n);
    const size_t sa = pair_activation_size(la, n), sb = la == lb ? 0 : pair_activation_size(lb, n);
    ggml_cuda_pool_alloc<uint8_t> data(ctx.pool(), sa + sb);
    auto * pa = data.get();
    auto * pb = sb ? pa + sa : pa;
    auto stream = ctx.stream();
    if (!pack_pair_activations(static_cast<const float *>(x->data), la, pa, lb, pb, n, stream)) return false;
    CUDA_CHECK(cudaGetLastError());
    paired pair{{wa->data, pa, static_cast<float *>(a->data), wa->type, ka},
                {wb->data, pb, static_cast<float *>(b->data), wb->type, kb}, n, 0};
    const bool async_xx = !iq1m && n <= 16 && (ka == 7 || kb == 7) &&
        (ka != 7 || muse38kn::iq3::enabled_for(ctx, static_cast<const uint32_t *>(wa->data))) &&
        (kb != 7 || muse38kn::iq3::enabled_for(ctx, static_cast<const uint32_t *>(wb->data)));
    if (async_xx) {
        if (n <= 8) launch<1, true>(pair, stream);
        else        launch<2, true>(pair, stream);
        muse38kn::iq3::report();
    } else if (iq1m) {
        if (wb->type == GGML_TYPE_IQ1_M) std::swap(pair.left, pair.right);
        launch_iq1m(pair, stream);
    } else if (n <= 8) {
        launch<1>(pair, stream);
    } else if (n <= 16) {
        launch<2>(pair, stream);
    } else {
        launch<8>(pair, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    const char * route = prefill_width(n) ? "prefill-pair" : "mixed-pair";
    audit(wa, n, async_xx && ka == 7 ? "streamed-iq3-xxs-pair" : route);
    audit(wb, n, async_xx && kb == 7 ? "streamed-iq3-xxs-pair" : route);
    static const bool once = [] {
        GGML_LOG_INFO("Muse 38f mixed FFN fusion active\n");
        return true;
    }();
    (void) once;
    return true;
}

} // namespace muse_38f::ffn
