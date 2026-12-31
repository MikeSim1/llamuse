#pragma once
#include "muse-38f-dense-tile.cuh"
#include "muse-38g.h"
#include "muse-38kn-live-tune.cuh"
#include "muse-38kn-weight.cuh"
#include "../muse-38kn.h"

namespace muse_38f::dense {

template<ggml_type T, int Panels, int Warps>
constexpr int project_blocks = Warps == 4 ? (Panels == 4 ? 3 : 4) :
    (T == GGML_TYPE_Q2_K && Panels == 4 ? 4 : 5);

template<ggml_type T, int Panels, bool Register = false, int Warps = 2, bool Staged = false,
         bool Native = false, bool Vector = false>
static __global__ void __launch_bounds__(32*Warps, project_blocks<T, Panels, Warps>) project(
        const char * __restrict__ weights, const int4 * __restrict__ activation,
        float * __restrict__ dst, int K, int M, int n, schedule sched) {
    const int warp = threadIdx.y;
    static_assert(!Register || (Warps == 2 && !Staged));
    if constexpr (Register) {
        project_tile<T, Panels, true, store_logits, false, false, Vector>(weights, activation, dst, K, M, n, sched,
                                      (Warps*blockIdx.x + warp)*16, blockIdx.y*Panels, nullptr);
    } else {
        constexpr int pitch = Staged && !Native ? staging<T>::tuned_pitch : staging<T>::bytes;
        __shared__ __align__(16) char ring[Warps][32*pitch];
        project_tile<T, Panels, false, store_logits, Staged, Native, Vector>(weights, activation, dst, K, M, n, sched,
            (Warps*blockIdx.x + warp)*16, blockIdx.y*Panels, ring[warp]);
    }
}

template<ggml_type T, int Panels, int Warps = 2, bool Staged = false, bool Native = false, bool Vector = false>
static muse38kn::tune::kernel project_resources(muse38kn::tune::route path) {
    cudaFuncAttributes attr{};
    int blocks = 0;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, project<T, Panels, false, Warps, Staged, Native, Vector>));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, project<T, Panels, false, Warps, Staged, Native, Vector>, 32*Warps, 0));
    return {path, Warps, blocks, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes};
}

template<ggml_type T, int Panels, bool Native, bool Vector>
static muse38kn::tune::route select_project(int device, int k, int m, int n, cudaStream_t stream,
                                           unsigned * live_legal = nullptr) {
    using namespace muse38kn::tune;
    const bool wide = muse38kn::enabled(3);
    const bool staged = muse38kn::enabled(10);
    if (!wide && !staged) return route::parent;
    const shape key{k, m, n, Panels};
    const int index = shape_index(key);
    const auto & info = ggml_cuda_info().devices[device];
    if (index < 0 || info.cc != GGML_CUDA_CC_AMPERE_GA10X || info.physical_share_count > 1) {
        return route::parent;
    }
    struct cached {
        int n = 0;
        route selected = route::parent;
        unsigned live_legal = 0;
    };
    static thread_local int prior_device = -1;
    static thread_local std::array<kernel,3> options{};
    static thread_local std::array<cached,12> choices{};
    if (prior_device != device) {
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone) return route::parent;
        options[0] = project_resources<T, Panels, 2, false, Native, Vector>(route::parent);
        if (wide) options[1] = project_resources<T, Panels, 4, false, Native, Vector>(route::four_warps);
        if (staged) options[2] = project_resources<T, Panels, 2, true, Native, Vector>(route::staged);
        choices = {};
        prior_device = device;
    }
    auto & choice = choices[index];
    // All tail widths share a grid. Prefill has one strip per 32 tokens.
    const int grid_width = n <= 16 ? Panels*8 : n;
    if (choice.n != grid_width) {
        const shape launch_shape{k, m, grid_width, Panels};
        const auto selected = choose(launch_shape, info.nsm, info.smpb, options, wide, staged);
        const unsigned legal = live_legal ?
            live_candidates(launch_shape, info.nsm, info.smpb, options, selected, wide, staged) : 0;
        choice = {grid_width, selected, legal};
        if (muse38kn::validate()) {
            GGML_LOG_INFO("Muse 38k-next SM86 type=%s k=%d m=%d n=%d route=%u\n",
                ggml_type_name(T), k, m, n, unsigned(selected));
        }
    }
    if (live_legal) *live_legal = choice.live_legal;
    return choice.selected;
}

template<ggml_type T, int Panels, bool Native, bool Vector>
static void launch_project(int device, const char * weights, const int4 * activation, float * dst,
                           int k, int m, int n, schedule sched, cudaStream_t stream) {
    using namespace muse38kn::tune;
    const unsigned strips = n <= 16 ? 1 : n/(8*Panels);
    unsigned legal = 0;
    const auto resource = select_project<T, Panels, Native, Vector>(device, k, m, n, stream,
        live_enabled() ? &legal : nullptr);
    live_trial::result decision{resource, false};
    if (legal & (legal - 1)) {
        decision = thread_tuner().begin(device, live_key({k, m, n, Panels}, T, Native, Vector),
            resource, legal, stream);
    }
    switch (decision.path) {
        case muse38kn::tune::route::four_warps:
            project<T, Panels, false, 4, false, Native, Vector><<<dim3(m/64, strips), dim3(32, 4), 0, stream>>>(
                weights, activation, dst, k, m, n, sched);
            break;
        case muse38kn::tune::route::staged:
            project<T, Panels, false, 2, true, Native, Vector><<<dim3(m/32, strips), dim3(32, 2), 0, stream>>>(
                weights, activation, dst, k, m, n, sched);
            break;
        case muse38kn::tune::route::parent:
            project<T, Panels, false, 2, false, Native, Vector><<<dim3(m/32, strips), dim3(32, 2), 0, stream>>>(
                weights, activation, dst, k, m, n, sched);
            break;
    }
    if (decision.sample) thread_tuner().finish(stream);
}

template<ggml_type T, bool Native, bool Vector>
static bool launch_layout(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                   const ggml_tensor * x, ggml_tensor * y, schedule sched) {
    const int k = int(w->ne[0]), m = int(w->ne[1]), n = int(x->ne[1]);
    if (k % (256*staging<T>::units) || uintptr_t(w->data) % staging<T>::width) return false;
    const int panels = (n+7)/8;
    ggml_cuda_pool_alloc<int4> act(ctx.pool(), size_t(k/256)*panels*MMQ_FEW_Q8_1_INT4);
    auto stream = ctx.stream();
    if constexpr (T == GGML_TYPE_Q2_K) {
        pack_q2k<<<dim3(panels*8, k/256), 64, 0, stream>>>(
            static_cast<const float4 *>(x->data), act.get(), k, n);
    } else {
        // Reuse ggml's lane-major Q8 quantizer. DS4 preserves the rounded
        // activation sums used for IQ1_S, all other formats here use D4.
        quantize_mmq_few_q8_1_cuda(x->data, x->type, act.get(),
                                  T == GGML_TYPE_IQ1_S ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4,
                                  false, k, k, int64_t(k)*n, int64_t(k)*n, n, 1, 1, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    const char * weights = static_cast<const char *>(w->data);
    float * dst = static_cast<float *>(y->data);
    const dim3 block(32,2);
    if constexpr (T == GGML_TYPE_IQ2_XS && !Native) {
        static const bool request_register = muse38g::enabled("MUSE_38G_REGISTER");
        // The 256-value block count is even, so every row has the same
        // alignment modulo four. Register shuffles must be warp-uniform.
        if (request_register && n <= 16) {
            if (n <= 8) {
                project<T,1,true,2,false,false,Vector><<<m/32, block, 0, stream>>>(weights, act.get(), dst, k, m, n, sched);
            } else {
                project<T,2,true,2,false,false,Vector><<<m/32, block, 0, stream>>>(weights, act.get(), dst, k, m, n, sched);
            }
            CUDA_CHECK(cudaGetLastError());
            static const bool reported = [] {
                GGML_LOG_INFO("Muse 38g register IQ2_XS dispatch active\n");
                return true;
            }();
            (void) reported;
            audit(w, n, "register-iq2-xs");
            return true;
        }
    }
    if (n <= 8) {
        launch_project<T,1,Native,Vector>(ctx.device, weights, act.get(), dst, k, m, n, sched, stream);
    } else if (n <= 16) {
        launch_project<T,2,Native,Vector>(ctx.device, weights, act.get(), dst, k, m, n, sched, stream);
    } else {
        // Full panels only. Grid Y indexes disjoint 32-token strips.
        launch_project<T,4,Native,Vector>(ctx.device, weights, act.get(), dst, k, m, n, sched, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    audit(w, n, Native ? "native-mma" : (Vector ? "vector-lookup" : prefill_width(n) ? "prefill-mma" : "dense-mma"));
    return true;
}

template<ggml_type T>
static bool launch(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                   const ggml_tensor * x, ggml_tensor * y, schedule sched) {
    const bool native = muse38kn_weight::live(w);
    if constexpr (T == GGML_TYPE_IQ2_XS || T == GGML_TYPE_IQ2_XXS) {
        if (muse38kn::enabled(2)) {
            return native ? launch_layout<T,true,true>(ctx, w, x, y, sched)
                          : launch_layout<T,false,true>(ctx, w, x, y, sched);
        }
    }
    return native ? launch_layout<T,true,false>(ctx, w, x, y, sched)
                  : launch_layout<T,false,false>(ctx, w, x, y, sched);
}

static bool run(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, ggml_tensor * y,
                int j, bool fallback) {
    // The 256-row route partitions output columns into independent panels.
    // Its internal grid does not require a stock MMQ tile as wide as x.
    if ((j < x->ne[1] && x->ne[1] != 256) || !canonical(ctx, w, x, y)) return false;
    const auto & device = ggml_cuda_info().devices[0];
    const int m = int(w->ne[1]);
    schedule sched;
    if (!plan(m, device.nsm, sched)) return false;
    // Match the installed reference tile policy. A future ggml config change
    // must not silently change the floating-point reduction order here.
    const auto cfg = ggml_cuda_mmq_get_config(w->type, j, fallback, device.cc, GGML_PREC_Q8);
    if (cfg.type != w->type || cfg.I != 128 || cfg.K_vram != 256 || !cfg.stream_k) return false;
    switch (w->type) {
        case GGML_TYPE_IQ1_S:   return launch<GGML_TYPE_IQ1_S>(ctx, w, x, y, sched);
        case GGML_TYPE_IQ2_XS:  return launch<GGML_TYPE_IQ2_XS>(ctx, w, x, y, sched);
        case GGML_TYPE_IQ2_XXS: return launch<GGML_TYPE_IQ2_XXS>(ctx, w, x, y, sched);
        case GGML_TYPE_Q2_0:    return launch<GGML_TYPE_Q2_0>(ctx, w, x, y, sched);
        case GGML_TYPE_Q2_K:    return launch<GGML_TYPE_Q2_K>(ctx, w, x, y, sched);
        case GGML_TYPE_Q3_K:    return launch<GGML_TYPE_Q3_K>(ctx, w, x, y, sched);
        case GGML_TYPE_IQ4_XS:  return launch<GGML_TYPE_IQ4_XS>(ctx, w, x, y, sched);
        default: return false;
    }
}
} // namespace muse_38f::dense
