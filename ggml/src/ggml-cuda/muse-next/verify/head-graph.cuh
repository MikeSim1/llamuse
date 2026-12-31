#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "../../mmq-few.cuh"
namespace muse_verify {
inline bool get_head_scale(const ggml_tensor * node, const ggml_tensor * from, float & scale, float & bias) {
    if (node->op != GGML_OP_SCALE || node->src[0] != from ||
        node->type != GGML_TYPE_F32 || !ggml_are_same_shape(node, from) ||
        !ggml_is_contiguous(node) || node->view_src) return false;
    std::memcpy(&scale, &node->op_params[0], sizeof(scale));
    std::memcpy(&bias, &node->op_params[1], sizeof(bias));
    return std::isfinite(scale) && std::isfinite(bias);
}

inline bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
    return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
}

inline void validate_head(ggml_backend_cuda_context & ctx, const ggml_tensor * logits, const winner * fused) {
    auto stream = ctx.stream();
    const int rows = int(logits->ne[1]);
    const size_t count = size_t(rows)*partitions;
    ggml_cuda_pool_alloc<winner> ref(ctx.pool(), count);
    reduce_logits<true><<<dim3(partitions, rows), threads, 0, stream>>>(
        static_cast<const float *>(logits->data), logits->nb[1] / sizeof(float), ref.get());
    CUDA_CHECK(cudaGetLastError());
    std::vector<winner> a(count), b(count);
    CUDA_CHECK(cudaMemcpyAsync(a.data(), fused, count*sizeof(winner), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(b.data(), ref.get(), count*sizeof(winner), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < count; ++i) {
        GGML_ASSERT(a[i].id == b[i].id && a[i].logit == b[i].logit &&
                    a[i].ties == b[i].ties && a[i].invalid == b[i].invalid);
    }
}
} // namespace muse_verify

int muse38kn_fuse_head(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    using namespace muse_verify;
    if (!muse38kn::enabled(4) || !active.armed || !active.plan.compact || active.submitted ||
        active.ambiguous || active.head_queued || ctx.device != 0 || ctx.curr_stream_no != 0 ||
        i + 1 >= graph->n_nodes || muse_next_has_native_plan()) {
        return 0;
    }
    auto * mat = graph->nodes[i];
    const auto * w = mat->src[0];
    const auto * x = mat->src[1];
    if (!w || !x || w->type != GGML_TYPE_IQ4_XS || w->ne[0] != 6656 || w->ne[1] != vocabulary ||
        std::strcmp(w->name, "output.weight") || mat->type != GGML_TYPE_F32 ||
        mat->ne[1] < 2 || mat->ne[1] > head_max_cols || mat->ne[1] != active.plan.size ||
        muse_hook::mode(w) || muse_native::live(w) || ggml_cuda_op_mul_mat_use_fwht(mat)) {
        return 0;
    }

    auto * first_scale = graph->nodes[i + 1];
    auto * out = first_scale;
    head_transform transform{};
    if (!get_head_scale(first_scale, mat, transform.scale, transform.bias)) return 0;
    int skip = 1;
    if (i + 4 < graph->n_nodes && (graph->nodes[i + 4]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        const auto * inverse = graph->nodes[i + 2];
        const auto * squash = graph->nodes[i + 3];
        auto * cap = graph->nodes[i + 4];
        float inverse_bias, cap_bias;
        if (get_head_scale(inverse, first_scale, transform.inverse_cap, inverse_bias) &&
            squash->op == GGML_OP_UNARY && ggml_get_unary_op(squash) == GGML_UNARY_OP_TANH &&
            squash->type == GGML_TYPE_F32 && squash->src[0] == inverse &&
            !squash->view_src && ggml_is_contiguous(squash) && ggml_are_same_shape(squash, mat) &&
            get_head_scale(cap, squash, transform.cap, cap_bias) &&
            inverse_bias == 0.f && cap_bias == 0.f && transform.inverse_cap > 0.f && transform.cap > 0.f &&
            ggml_can_fuse_subgraph(graph, i,
                {GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE}, {i + 4})) {
            out = cap;
            skip = 4;
        } else {
            transform.inverse_cap = transform.cap = 0.f;
        }
    }
    if ((skip == 1 && !ggml_can_fuse_subgraph(graph, i, {GGML_OP_MUL_MAT, GGML_OP_SCALE}, {i + 1})) ||
        std::strcmp(out->name, "result_output") || !(out->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !out->data || !out->buffer || out->buffer->buft != ggml_backend_cuda_buffer_type(0) ||
        !w->data || !x->data || overlap(out, w) || overlap(out, x)) {
        return 0;
    }
    for (int j = 1; j <= skip; ++j) {
        if (ggml_cuda_internal_async_reads(ctx, graph->nodes[i + j])) return 0;
    }
    auto stream = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return 0;

    static const int mode = std::getenv("MUSE_GEMM0") ? std::atoi(std::getenv("MUSE_GEMM0")) : 0;
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int n = int(mat->ne[1]);
    const bool few = (mode & 1) == 0 && ggml_cuda_should_use_mmq_few(w, x, nullptr, mat, dev.cc);
    if (ggml_cuda_should_use_mmf(w->type, dev.cc, dev.warp_size, w->ne, w->nb, n, false) ||
        (!few && (ggml_cuda_should_use_mmvf(w, x, mat->type, dev.cc, dev.warp_size, n, false) ||
            !(mode & 2) || !ggml_cuda_should_use_mmq(w->type, dev.cc, n, 0)))) {
        return 0;
    }
    auto & scratch = active.memory;
    if (!scratch.allocate() || !scratch.allocate_head()) return 0;

    const auto project = few ? muse38kn_head_project_few : muse38kn_head_project_dense;
    if (!project(ctx, mat, out, transform, scratch.head_tiles_cuda)) return 0;
    merge_head_tiles<<<dim3(partitions, n), threads, 0, stream>>>(
        scratch.head_tiles_cuda, n, scratch.partitions_cuda);
    CUDA_CHECK(cudaPeekAtLastError());
    if (muse38kn::validate()) validate_head(ctx, out, scratch.partitions_cuda);

    // The queue reuses these results only within the same armed tree and stream.
    CUDA_CHECK(cudaEventRecord(scratch.complete, stream));
    active.head_output = out;
    active.head_data = out->data;
    active.head_stream = stream;
    active.head_queued = true;
    static const bool reported = [] {
        GGML_LOG_INFO("Muse 38k-next IQ4_XS output projection and greedy reduction active\n");
        return true;
    }();
    (void) reported;
    return skip;
}
#else
int muse38kn_fuse_head(ggml_backend_cuda_context &, const ggml_cgraph *, int) { return 0; }
#endif
