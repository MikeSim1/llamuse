#pragma once

#include "muse-38j-tree-kernel.cuh"

#include <algorithm>
#include <cstring>

namespace muse38j_tree_cuda {

inline thread_local resources active;

inline bool enabled() {
    static const bool enabled = muse38g::flag_one("MUSE_38J") && muse38g::flag_one("MUSE_38J_GPU");
    return enabled;
}

inline int copy_stride(int source_stride) {
    return muse38j_pool::enabled() ? std::min(compact_stride, source_stride) : muse38j_pool::narrow_values;
}

inline bool capture(ggml_backend_t backend, const ggml_tensor * tensor, const void * owner) {
    if (!enabled() || !owner) return false;
    auto & r = active;
    r.owner = nullptr;
    r.current = false;
    if (!backend || !ggml_backend_is_cuda(backend) || !tensor || !tensor->data ||
        tensor->type != GGML_TYPE_F32 || tensor->ne[0] < muse38j_pool::narrow_values ||
        tensor->ne[0] > INT32_MAX || tensor->ne[1] < 8 || tensor->ne[1] > muse38j_tree::max_rows ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1 || !ggml_is_contiguous(tensor)) return false;
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    const auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (ctx.device != 0 || ggml_cuda_info().devices[0].cc != GGML_CUDA_CC_AMPERE_GA10X ||
        !buffer || buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) return false;
    ggml_cuda_set_device(ctx.device);
    auto stream = ctx.stream();
    cudaStreamCaptureStatus status;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone ||
        !r.allocate()) return false;
    if (r.captured_stream && r.captured_stream != stream && cudaStreamWaitEvent(stream, r.captured, 0) != cudaSuccess) {
        return false;
    }
    const int source_stride = int(tensor->ne[0]);
    const int width = copy_stride(source_stride);
    if (cudaMemcpy2DAsync(r.device_lattice, compact_stride * sizeof(float), tensor->data, tensor->nb[1],
            width * sizeof(float), tensor->ne[1], cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaEventRecord(r.captured, stream) != cudaSuccess) return false;
    r.captured_stream = stream;
    r.owner = owner;
    r.row_stride = width;
    r.source_stride = source_stride;
    r.lattice_rows = int(tensor->ne[1]);
    return true;
}

inline bool same(const ggml_muse_38j_tree_result & a, const ggml_muse_38j_tree_result & b) {
    if (a.rows != b.rows || a.leaves != b.leaves || a.deepest != b.deepest || a.shape_index != b.shape_index) return false;
    for (int i = 0; i < a.rows; ++i) {
        if (a.parent[i] != b.parent[i] || a.depth[i] != b.depth[i] ||
            a.pred[i] != b.pred[i] || a.token[i] != b.token[i] ||
            std::abs(a.score[i] - b.score[i]) > 1e-10 * std::max(a.score[i], b.score[i])) return false;
    }
    return true;
}

inline bool build(const ggml_muse_38j_tree_request * request, ggml_muse_38j_tree_result * result) {
    if (!enabled()) return false;
    auto & r = active;
    r.current = false;
    if (!request || !result || request->row_stride < muse38j_pool::narrow_values) return false;
    if (!ggml_cuda_info().device_count || ggml_cuda_info().devices[0].cc != GGML_CUDA_CC_AMPERE_GA10X) return false;
    ggml_cuda_set_device(0);
    if (!r.allocate()) return false;

    auto & packet = *r.host_input;
    packet = {};
    auto & input = packet.options;
    input.lattice_rows = request->lattice_rows;
    input.rows = request->rows;
    input.anchor = request->anchor;
    input.vocabulary = request->vocabulary;
    input.leaf_cap = request->leaf_cap;
    input.eog_count = request->eog_count;
    input.second_count = request->second_count;
    std::memcpy(input.eog, request->eog, sizeof(input.eog));
    std::memcpy(input.second, request->second, sizeof(input.second));
    if (request->fork_profile) input.fork = *static_cast<const muse38j::fork_profile *>(request->fork_profile);
    if (request->recycle_count < 0 || request->recycle_count > GGML_MUSE_38J_MAX_RECYCLE ||
        (request->recycle_count > 0 && !request->recycle)) return false;
    input.recycle_count = request->recycle_count;
    if (input.recycle_count > 0) {
        std::copy_n(request->recycle, input.recycle_count, input.recycle);
    }
    if (request->shape_count < 0 || request->shape_count > GGML_MUSE_38J_MAX_SHAPES) return false;
    packet.shape_count = request->shape_count;
    for (int i = 0; i < packet.shape_count; ++i) {
        const auto & shape = request->shape[i];
        if (!muse38j_tree_score::finite(shape.verifier_us) || shape.verifier_us < 0 ||
            !muse38j_tree_score::finite(shape.correction)) return false;
        packet.shapes[i] = shape;
        input.rows = shape.rows;
        input.leaf_cap = shape.leaf_cap;
        if (!muse38j_tree::valid(input)) return false;
    }
    if (!packet.shape_count && !muse38j_tree::valid(input)) return false;

    const bool resident = request->draft_context && r.owner == request->draft_context &&
        r.source_stride == request->row_stride && input.lattice_rows <= r.lattice_rows;
    const int width = resident ? r.row_stride : copy_stride(request->row_stride);
    // Narrow and wide rows have different set widths. The device allocation
    // always uses the wide pitch, while the logical width omits stale trailers.
    r.host_input->stride = width;
    if (r.captured_stream && cudaStreamWaitEvent(r.stream, r.captured, 0) != cudaSuccess) return false;
    if (!resident) {
        if (!request->host_lattice) return false;
        for (int i = 0; i < input.lattice_rows; ++i) {
            std::memcpy(r.host_lattice + i * compact_stride, request->host_lattice + i * request->row_stride,
                width * sizeof(float));
        }
        r.owner = nullptr;
        if (cudaMemcpy2DAsync(r.device_lattice, compact_stride * sizeof(float), r.host_lattice,
                compact_stride * sizeof(float), width * sizeof(float), input.lattice_rows,
                cudaMemcpyHostToDevice, r.stream) != cudaSuccess) return false;
    }
    if (cudaGraphLaunch(r.exec, r.stream) != cudaSuccess || cudaStreamSynchronize(r.stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(r.stream);
        (void)cudaGetLastError();
        return false;
    }
    if (!r.host_result->rows) return false;
    const int chosen = r.host_result->shape_index;
    if (packet.shape_count ? (chosen < 0 || chosen >= packet.shape_count ||
            r.host_result->rows != packet.shapes[chosen].rows) :
            (chosen != -1 || r.host_result->rows != input.rows)) return false;

    if (muse38g::flag_one("MUSE_38J_VALIDATE") || (r.fused_graph && muse38kn::validate())) {
        ggml_muse_38j_tree_result expected{};
        muse38j_tree::scratch work{};
        const float * reference = request->host_lattice;
        int pitch = request->row_stride;
        if (!reference) {
            if (cudaMemcpy2D(r.host_lattice, compact_stride * sizeof(float), r.device_lattice,
                    compact_stride * sizeof(float), width * sizeof(float), input.lattice_rows,
                    cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            reference = r.host_lattice;
            pitch = compact_stride;
        }
        if (!packet.shape_count) {
            muse38j_tree::build(input, reference, pitch, expected, work, width);
        }
        double best_rate = -1;
        for (int i = 0; i < packet.shape_count; ++i) {
            const auto & shape = packet.shapes[i];
            input.rows = shape.rows;
            input.leaf_cap = shape.leaf_cap;
            ggml_muse_38j_tree_result candidate{};
            if (!muse38j_tree::build(input, reference, pitch, candidate, work, width)) continue;
            const double rate = muse38j_tree::rate(shape, candidate);
            if (rate > best_rate) {
                best_rate = rate;
                expected = candidate;
                expected.shape_index = i;
            }
        }
        if (!same(expected, *r.host_result)) {
            GGML_LOG_WARN("Muse 38j CUDA tree parity failure, using CPU tree\n");
            return false;
        }
        if (!r.logged_validation) {
            GGML_LOG_INFO("Muse 38j CUDA tree matched CPU construction\n");
            r.logged_validation = true;
        }
    }
    *result = *r.host_result;
    r.current = true;
    const unsigned source_bit = resident ? 1u : 2u;
    if (!(r.logged_sources & source_bit)) {
        GGML_LOG_INFO("Muse 38j CUDA tree graph active, source=%s\n", resident ? "device" : "host");
        r.logged_sources |= source_bit;
        if (r.fused_graph) {
            GGML_LOG_INFO("Muse 38k-next fused DFlash2 tree active, source=%s\n", resident ? "device" : "host");
        }
    }
    return true;
}

inline const ggml_muse_38j_tree_result * matching_tree(int device, int rows,
        const int * parent, const int32_t * token) {
    const auto & r = active;
    if (!enabled() || device != 0 || !r.current || !parent || !token || rows < 1 ||
        rows != r.host_result->rows) return nullptr;
    for (int i = 0; i < rows; ++i) {
        if (parent[i] != r.host_result->parent[i] || token[i] != r.host_result->token[i]) return nullptr;
    }
    return r.device_result;
}

} // namespace muse38j_tree_cuda
