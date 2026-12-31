#pragma once

#include "head-route.cuh"

namespace muse_38f::dense {
template<int Panels>
static __global__ void __launch_bounds__(64, 5) project_head(
        const char * w, const int4 * x, float * output, int k, int m, int n, schedule sched,
        muse_verify::head_transform transform, muse_verify::winner * tiles) {
    using S = staging<GGML_TYPE_IQ4_XS>;
    __shared__ __align__(16) char ring[2][32*S::bytes];
    const int warp = threadIdx.y;
    const int tile = 2*blockIdx.x + warp;
    project_tile<GGML_TYPE_IQ4_XS, Panels, false>(w, x, output, k, m, n, sched,
        tile*muse_verify::head_tile_vocab, 0, ring[warp],
        muse_verify::head_epilogue<Panels>{transform, tiles, tile, n});
}
} // namespace muse_38f::dense

bool muse38kn_head_project_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * mat,
        ggml_tensor * out, muse_verify::head_transform transform, muse_verify::winner * tiles) {
    const auto * w = mat->src[0];
    const auto * x = mat->src[1];
    if (!muse_38f::canonical(ctx, w, x, mat) || w->type != GGML_TYPE_IQ4_XS ||
        w->ne[0] != 6656 || w->ne[1] != muse_verify::vocabulary || x->ne[1] < 2 ||
        x->ne[1] > muse_verify::head_max_cols || ggml_get_src_scale(mat, 0)) {
        return false;
    }
    const int k = int(w->ne[0]), m = int(w->ne[1]), n = int(x->ne[1]);
    const auto & dev = ggml_cuda_info().devices[0];
    if (ggml_cuda_mmq_get_prec_src1(w->type, ggml_prec_get_src(mat, 1), dev.cc) != GGML_PREC_Q8) {
        return false;
    }
    int nthreads = 0;
    const bool fallback = ggml_cuda_mmq_needs_fallback(m);
    const int j = ggml_cuda_mmq_get_J_best(w->type, n, fallback, dev.cc, dev.smpbo, GGML_PREC_Q8, &nthreads);
    if (j < n) return false;
    const auto cfg = ggml_cuda_mmq_get_config(w->type, j, fallback, dev.cc, GGML_PREC_Q8);
    muse_38f::dense::schedule sched;
    if (cfg.type != w->type || cfg.I != 128 || cfg.K_vram != 256 || !cfg.stream_k ||
        !muse_38f::dense::plan(m, dev.nsm, sched)) return false;
    using S = muse_38f::dense::staging<GGML_TYPE_IQ4_XS>;
    if (k % (256*S::units) || uintptr_t(w->data) % S::width) return false;

    const auto stream = ctx.stream();
    const int panels = (n + 7)/8;
    ggml_cuda_pool_alloc<int4> act(ctx.pool(), size_t(k/256)*panels*MMQ_FEW_Q8_1_INT4);
    quantize_mmq_few_q8_1_cuda(x->data, x->type, act.get(), mmq_get_q8_1_ds_layout(w->type),
        false, k, k, int64_t(k)*n, int64_t(k)*n, n, 1, 1, stream);
    CUDA_CHECK(cudaGetLastError());
    const auto * weights = static_cast<const char *>(w->data);
    auto * y = static_cast<float *>(out->data);
    const dim3 block(32, 2);
    const int grid = m/(2*muse_verify::head_tile_vocab);
    if (panels == 1) {
        muse_38f::dense::project_head<1><<<grid, block, 0, stream>>>(
            weights, act.get(), y, k, m, n, sched, transform, tiles);
    } else {
        muse_38f::dense::project_head<2><<<grid, block, 0, stream>>>(
            weights, act.get(), y, k, m, n, sched, transform, tiles);
    }
    CUDA_CHECK(cudaGetLastError());
    muse_38f::audit(w, n, "fused-dense-iq4-head");
    return true;
}
