#pragma once

#include "convert.cuh"
#include "muse-38j-pool.h"
#include "muse-38kn-selector.cuh"

static __device__ int muse38j_pool_width(const float * shortlist, int row) {
    using namespace muse38j_pool;
    return shortlist[row * shortlist_values + 2 * wide_width] == 1.0f ? wide_width : narrow_width;
}

static __global__ void muse38j_pool_layout(
        const float * narrow, const float * shortlist, float * dst, int stride) {
    using namespace muse38j_pool;
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    float * out = dst + row * stride;
    if (row == 0) {
        if (col == 0) {
            out[marker_offset] = active_marker;
        }
        return;
    }

    for (int j = col; j < narrow_values; j += blockDim.x) {
        out[j] = narrow[row * narrow_values + j];
    }

    const int width = muse38j_pool_width(shortlist, row);
    const int predecessors = row == 1 ? 1 : muse38j_pool_width(shortlist, row - 1);
    const float marker = row_marker(width, predecessors);
    if (marker != 0.0f) {
        if (col == 0) {
            out[marker_offset] = marker;
        }
        if (col < width) {
            out[narrow_values + col] = shortlist[row * shortlist_values + col];
        }
    }
}

template<typename Predecessor, typename Successor, bool Staged = false>
static __global__ void muse38j_pool_scores(
        const float * narrow, const float * shortlist, const float * gate, const int * anchor,
        const Predecessor * previous_weight, const Successor * next_weight, float * dst,
        int rank, int stride, float cap) {
    using namespace muse38j_pool;
    const int row = blockIdx.y + 1;
    const int width = muse38j_pool_width(shortlist, row);
    const int predecessors = row == 1 ? 1 : muse38j_pool_width(shortlist, row - 1);
    if (row_marker(width, predecessors) == 0.0f) {
        return;
    }

    const float * ids = shortlist + row * shortlist_values;
    const float * previous_ids = ids - shortlist_values;
    float * scores = dst + row * stride + narrow_values + width;
    const float * original = narrow + row * narrow_values + narrow_width;
    const float * gate_row = gate + row * rank;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
            index < width * predecessors; index += blockDim.x * gridDim.x) {
        const int cand = index % width;
        const int pred = index / width;
        if (cand < narrow_width && pred < narrow_width) {
            // These scores were already computed by the original selector.
            scores[index] = original[pred * narrow_width + cand];
            continue;
        }
        const int prev_id = row == 1 ? anchor[0] : int(previous_ids[pred]);
        const int next_id = int(ids[cand]);
        const size_t previous_row = Staged ? size_t(row) * wide_width + pred : size_t(prev_id);
        const size_t next_row = Staged ? size_t(row) * wide_width + cand : size_t(next_id);
        const auto * previous = previous_weight + previous_row * rank;
        const auto * next = next_weight + next_row * rank;
        float dot = 0.0f;
        for (int k = 0; k < rank; ++k) {
            const float cond = __fmul_rn(ggml_cuda_cast<float>(previous[k]), gate_row[k]);
            dot = fmaf(ggml_cuda_cast<float>(next[k]), cond, dot);
        }
        const float score = __fadd_rn(dot, ids[wide_width + cand]);
        // Fast-math tanhf can drift enough to change near-tied wide scores
        // at rank 256. expm1 on a nonpositive argument also avoids
        // cancellation around zero and cannot overflow at saturation.
        if (cap > 0.f) {
            const float delta = expm1f(-2.f*fabsf(score*(1.f/cap)));
            scores[index] = copysignf(cap*(-delta/(2.f + delta)), score);
        } else {
            scores[index] = score;
        }
    }
}

static bool ggml_cuda_muse38j_pool_weight_supported(const ggml_tensor * weight) {
    return ggml_is_contiguous(weight) && ggml_is_matrix(weight) &&
        (weight->type == GGML_TYPE_F32 || weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_BF16);
}

static bool ggml_cuda_muse38j_pool_scores_supported(const ggml_tensor * op) {
    const auto * narrow = op->src[0];
    const auto * shortlist = op->src[1];
    const auto * gate = op->src[2];
    const auto * anchor = op->src[3];
    const auto * previous = op->src[4];
    const auto * next = op->src[5];
    return narrow && shortlist && gate && anchor && previous && next &&
        ggml_cuda_muse38j_pool_weight_supported(previous) && ggml_cuda_muse38j_pool_weight_supported(next) &&
        ggml_is_contiguous(narrow) && ggml_is_contiguous(shortlist) && ggml_is_contiguous(gate) &&
        ggml_is_contiguous(anchor) && ggml_is_contiguous(op) &&
        narrow->type == GGML_TYPE_F32 && shortlist->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
        anchor->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
        ggml_is_matrix(op) && ggml_is_matrix(narrow) && ggml_is_matrix(shortlist) && ggml_is_matrix(gate) &&
        (op->ne[1] == 8 || op->ne[1] == 16) && op->ne[0] > muse38j_pool::marker_offset &&
        narrow->ne[1] == op->ne[1] && shortlist->ne[1] == op->ne[1] && gate->ne[1] == op->ne[1] &&
        narrow->ne[0] == muse38j_pool::narrow_values && shortlist->ne[0] == muse38j_pool::shortlist_values &&
        ggml_nelements(anchor) == 1 && gate->ne[0] == previous->ne[0] && gate->ne[0] == next->ne[0] &&
        previous->ne[1] == next->ne[1];
}

template<typename Predecessor, typename Successor>
static void ggml_cuda_muse38j_launch_scores(
        cudaStream_t stream, ggml_tensor * op, float cap) {
    const auto * narrow = op->src[0];
    const auto * shortlist = op->src[1];
    const auto * gate = op->src[2];
    const auto * anchor = op->src[3];
    const auto * previous = op->src[4];
    const auto * next = op->src[5];
    muse38j_pool_scores<<<dim3(8, op->ne[1] - 1), 128, 0, stream>>>(
            (const float *) narrow->data, (const float *) shortlist->data, (const float *) gate->data,
            (const int *) anchor->data, (const Predecessor *) previous->data, (const Successor *) next->data,
            (float *) op->data, gate->ne[0], op->ne[0], cap);
}

template<typename Predecessor>
static void ggml_cuda_muse38j_launch_next(cudaStream_t stream, ggml_tensor * op, float cap) {
    switch (op->src[5]->type) {
        case GGML_TYPE_F32:  ggml_cuda_muse38j_launch_scores<Predecessor, float>(stream, op, cap); break;
        case GGML_TYPE_F16:  ggml_cuda_muse38j_launch_scores<Predecessor, half>(stream, op, cap); break;
        case GGML_TYPE_BF16: ggml_cuda_muse38j_launch_scores<Predecessor, nv_bfloat16>(stream, op, cap); break;
        default: GGML_ABORT("Unsupported DFlash2 successor type");
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template<typename Weight, bool Previous>
static __global__ void muse38kn_stage_pool_rows(
        const Weight * weights, muse38kn::selector::cache_view cache, const float * shortlist,
        const int * anchor, float * output, int64_t vocabulary) {
    using namespace muse38j_pool;
    const int row = blockIdx.y + 1;
    const int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int width = muse38j_pool_width(shortlist, row);
    const int predecessors = row == 1 ? 1 : muse38j_pool_width(shortlist, row - 1);
    if (row_marker(width, predecessors) == 0.f || col >= (Previous ? predecessors : width)) {
        return;
    }
    const int id = Previous && row == 1 ? anchor[0] :
            int(shortlist[(Previous ? row - 1 : row) * shortlist_values + col]);
    auto * dest = output + (size_t(row) * wide_width + col) * muse38kn::selector::rank;
    if (id < 0 || id >= vocabulary) {
        for (int i = threadIdx.x & 31; i < muse38kn::selector::rank; i += 32) {
            dest[i] = 0.f;
        }
        return;
    }
    muse38kn::selector::read_row(weights, cache, id, dest);
}

template<bool Previous>
static void muse38kn_launch_pool_stage(
        cudaStream_t stream, const ggml_tensor * source, muse38kn::selector::cache_view cache,
        const ggml_tensor * op, float * values) {
    constexpr int threads = 128;
    const dim3 blocks(muse38j_pool::wide_width / (threads / 32), op->ne[1] - 1);
    const auto * shortlist = static_cast<const float *>(op->src[1]->data);
    const auto * anchor = static_cast<const int *>(op->src[3]->data);
    switch (source->type) {
        case GGML_TYPE_BF16:
            muse38kn_stage_pool_rows<nv_bfloat16, Previous><<<blocks, threads, 0, stream>>>(
                    static_cast<const nv_bfloat16 *>(source->data), cache, shortlist, anchor, values, source->ne[1]);
            return;
        case GGML_TYPE_F16:
            muse38kn_stage_pool_rows<half, Previous><<<blocks, threads, 0, stream>>>(
                    static_cast<const half *>(source->data), cache, shortlist, anchor, values, source->ne[1]);
            return;
        case GGML_TYPE_F32:
            muse38kn_stage_pool_rows<float, Previous><<<blocks, threads, 0, stream>>>(
                    static_cast<const float *>(source->data), cache, shortlist, anchor, values, source->ne[1]);
            return;
        default:
            GGML_ABORT("Unsupported mapped DFlash2 selector type");
    }
}

static bool muse38kn_try_pool_stage(ggml_backend_cuda_context & ctx, ggml_tensor * op, float cap) {
    if (!muse38kn::enabled(12)) {
        return false;
    }
    const auto * previous = op->src[4];
    const auto * next = op->src[5];
    const auto previous_cache = ggml_cuda_muse_38kn_selector_cache(previous, ctx.device);
    const auto next_cache = ggml_cuda_muse_38kn_selector_cache(next, ctx.device);
    if (!previous_cache.mapped && !next_cache.mapped) {
        return false;
    }

    const size_t n = size_t(op->ne[1]) * muse38j_pool::wide_width * muse38kn::selector::rank;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), 2 * n);
    auto * previous_values = scratch.get();
    auto * next_values = previous_values + n;
    const auto stream = ctx.stream();
    muse38kn_launch_pool_stage<true>(stream, previous, previous_cache, op, previous_values);
    muse38kn_launch_pool_stage<false>(stream, next, next_cache, op, next_values);
    muse38j_pool_scores<float, float, true><<<dim3(8, op->ne[1] - 1), 128, 0, stream>>>(
            static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data),
            static_cast<const float *>(op->src[2]->data), static_cast<const int *>(op->src[3]->data),
            previous_values, next_values, static_cast<float *>(op->data),
            muse38kn::selector::rank, op->ne[0], cap);
    return true;
}
#endif

static void ggml_cuda_muse38j_pool_scores(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    GGML_ASSERT(ggml_cuda_muse38j_pool_scores_supported(op));
    const auto stream = ctx.stream();
    float cap;
    memcpy(&cap, op->op_params + GGML_INTERNAL_OP_PARAMS, sizeof(cap));
    CUDA_CHECK(cudaMemsetAsync(op->data, 0, ggml_nbytes(op), stream));
    muse38j_pool_layout<<<op->ne[1], 128, 0, stream>>>(
            (const float *) op->src[0]->data, (const float *) op->src[1]->data, (float *) op->data, op->ne[0]);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (muse38kn_try_pool_stage(ctx, op, cap)) {
        return;
    }
#endif
    switch (op->src[4]->type) {
        case GGML_TYPE_F32:  ggml_cuda_muse38j_launch_next<float>(stream, op, cap); break;
        case GGML_TYPE_F16:  ggml_cuda_muse38j_launch_next<half>(stream, op, cap); break;
        case GGML_TYPE_BF16: ggml_cuda_muse38j_launch_next<nv_bfloat16>(stream, op, cap); break;
        default: GGML_ABORT("Unsupported DFlash2 predecessor type");
    }
}
