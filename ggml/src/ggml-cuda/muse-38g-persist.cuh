#pragma once

#include "common.cuh"
#include "internal-ops.cuh"
#include "muse-38g.h"

#include <cmath>

namespace muse38g {
namespace persistent {

struct qk_params {
    const float * input;
    const float4 * weights;
    const int32_t * positions;
    const float * factors;
    float4 * output;
    int heads;
    int rows;
    int64_t input_head_stride;
    int64_t input_token_stride;
    float epsilon;
    float theta_scale;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float corr_low;
    float corr_high;
};

static constexpr int warps_per_block = 4;
static constexpr int head_width = 128;
static constexpr int max_tokens = 32;

static __device__ __forceinline__ void norm_rope_row(const qk_params & p, int row, int lane, float4 weights) {
    const int token = row / p.heads;
    const int head = row % p.heads;
    const float * input = p.input + token * p.input_token_stride + head * p.input_head_stride;
    // Reproduce the original 64-lane scalar accumulation in one warp.
    const float a = input[lane];
    const float b = input[lane + WARP_SIZE];
    const float c = input[lane + 2 * WARP_SIZE];
    const float d = input[lane + 3 * WARP_SIZE];
    const float sum_a = warp_reduce_sum(fmaf(c, c, a*a));
    const float sum_b = warp_reduce_sum(fmaf(d, d, b*b));
    const float scale = rsqrtf((sum_a + sum_b) / head_width + p.epsilon);
    const float4 x = reinterpret_cast<const float4 *>(input)[lane];
    const float4 normalized = make_float4(
            (scale * x.x) * weights.x, (scale * x.y) * weights.y,
            (scale * x.z) * weights.z, (scale * x.w) * weights.w);
    float4 rotated;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int channel_pair = 2 * lane + pair;
        const float theta_base = p.positions[token] * powf(p.theta_scale, float(channel_pair));
        const float factor = p.factors ? p.factors[channel_pair] : 1.0f;
        const float theta_extrap = theta_base / factor;
        const float theta_interp = p.freq_scale * theta_extrap;
        float theta = theta_interp;
        float magnitude = p.attn_factor;
        if (p.ext_factor != 0.0f) {
            const float y = (channel_pair - p.corr_low) / max(0.001f, p.corr_high - p.corr_low);
            const float ramp = (1.0f - min(1.0f, max(0.0f, y))) * p.ext_factor;
            theta = theta_interp * (1 - ramp) + theta_extrap * ramp;
            magnitude *= 1.0f + 0.1f * logf(1.0f / p.freq_scale);
        }
        const float cosine = cosf(theta) * magnitude;
        const float sine = sinf(theta) * magnitude;
        const float x0 = pair == 0 ? normalized.x : normalized.z;
        const float x1 = pair == 0 ? normalized.y : normalized.w;
        const float y0 = x0 * cosine - x1 * sine;
        const float y1 = x0 * sine + x1 * cosine;
        if (pair == 0) {
            rotated.x = y0;
            rotated.y = y1;
        } else {
            rotated.z = y0;
            rotated.w = y1;
        }
    }
    // The vector load above must complete across the warp before an in-place store.
    ggml_cuda_syncwarp();
    p.output[row * WARP_SIZE + lane] = rotated;
}

// Each resident warp walks independent query or key rows. Both streams
// share one launch, and the normalized activations stay in registers.
static __global__ void __launch_bounds__(warps_per_block * WARP_SIZE) qk_norm_rope(qk_params q, qk_params k) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int first_row = blockIdx.x * warps_per_block + warp;
    const int stride = gridDim.x * warps_per_block;
    if (first_row < q.rows) {
        const float4 weights = q.weights[lane];
        for (int row = first_row; row < q.rows; row += stride) {
            norm_rope_row(q, row, lane, weights);
        }
    }
    const int first_key = (first_row + (stride - q.rows % stride)) % stride;
    if (first_key < k.rows) {
        const float4 weights = k.weights[lane];
        for (int row = first_key; row < k.rows; row += stride) {
            norm_rope_row(k, row, lane, weights);
        }
    }
}

static inline bool disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b->data);
    return x <= y ? y - x >= ggml_nbytes(a) : x - y >= ggml_nbytes(b);
}

static inline bool matches(ggml_cgraph * graph, int index) {
    if (index < 0 || index >= graph->n_nodes - 2 ||
            !ggml_can_fuse_subgraph(graph, index, {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE}, {index + 2})) {
        return false;
    }
    const auto * norm = graph->nodes[index];
    const auto * mul = graph->nodes[index + 1];
    const auto * rope = graph->nodes[index + 2];
    if (mul->src[0] != norm || rope->src[0] != mul || norm->ne[0] != head_width ||
            norm->ne[1] <= 0 || norm->ne[1] > 32 || norm->ne[2] <= 0 ||
            norm->ne[2] > max_tokens || norm->ne[3] != 1 ||
            (!std::strstr(mul->name, "Qcur_normed") && !std::strstr(mul->name, "Kcur_normed"))) {
        return false;
    }

    const auto * input = norm->src[0];
    const auto * weights = mul->src[1];
    const auto * positions = rope->src[1];
    const auto * factors = rope->src[2];
    const auto aligned = [](const ggml_tensor * t, ggml_type type, size_t alignment) {
        return t && t->data && t->type == type && reinterpret_cast<uintptr_t>(t->data) % alignment == 0;
    };
    if (!aligned(input, GGML_TYPE_F32, sizeof(float4)) ||
            input->nb[0] != sizeof(float) || input->nb[1] % sizeof(float4) ||
            input->nb[2] % sizeof(float4) ||
            !aligned(norm, GGML_TYPE_F32, sizeof(float4)) || !ggml_is_contiguous(norm) ||
            !aligned(mul, GGML_TYPE_F32, sizeof(float4)) || !ggml_is_contiguous(mul) ||
            !aligned(rope, GGML_TYPE_F32, sizeof(float4)) || !ggml_is_contiguous(rope) ||
            !ggml_are_same_shape(input, norm) || !ggml_are_same_shape(mul, norm) ||
            !ggml_are_same_shape(rope, norm) ||
            !aligned(weights, GGML_TYPE_F32, sizeof(float4)) || !ggml_is_vector(weights) ||
            !ggml_is_contiguous(weights) || weights->ne[0] != head_width ||
            !aligned(positions, GGML_TYPE_I32, sizeof(int32_t)) || !ggml_is_vector(positions) ||
            !ggml_is_contiguous(positions) || positions->ne[0] != norm->ne[2] ||
            (factors && (!aligned(factors, GGML_TYPE_F32, sizeof(float)) || !ggml_is_vector(factors) ||
                        !ggml_is_contiguous(factors) || factors->ne[0] != head_width / 2))) {
        return false;
    }

    // An equal-base update is safe only if a warp reads and writes the same head.
    const bool inplace = rope->data == input->data && ggml_is_contiguous(input);
    if ((!inplace && !disjoint(rope, input)) || !disjoint(rope, weights) ||
            !disjoint(rope, positions) || (factors && !disjoint(rope, factors))) {
        return false;
    }

    return ggml_get_op_params_i32(rope, 1) == head_width &&
           ggml_get_op_params_i32(rope, 2) == GGML_ROPE_TYPE_NORMAL &&
           ggml_get_op_params_i32(rope, 15) == 0;
}

static inline bool parameters(ggml_cgraph * graph, int index, qk_params & out) {
    const auto * norm = graph->nodes[index];
    const auto * mul = graph->nodes[index + 1];
    const auto * rope = graph->nodes[index + 2];
    const auto * input = norm->src[0];
    const auto * factors = rope->src[2];
    const float freq_base = ggml_get_op_params_f32(rope, 5);
    const float freq_scale = ggml_get_op_params_f32(rope, 6);
    const float ext_factor = ggml_get_op_params_f32(rope, 7);
    const float attn_factor = ggml_get_op_params_f32(rope, 8);
    const float epsilon = ggml_get_op_params_f32(norm, 0);
    if (!(freq_base > 0 && freq_scale > 0 && epsilon >= 0) ||
            !std::isfinite(freq_base) || !std::isfinite(freq_scale) || !std::isfinite(epsilon) ||
            !std::isfinite(ext_factor) || !std::isfinite(attn_factor)) {
        return false;
    }

    float corr[2] = {};
    if (ext_factor != 0.0f) {
        const int n_ctx_orig = ggml_get_op_params_i32(rope, 4);
        const float beta_fast = ggml_get_op_params_f32(rope, 9);
        const float beta_slow = ggml_get_op_params_f32(rope, 10);
        if (!(freq_base > 1 && n_ctx_orig > 0 && beta_fast > 0 && beta_slow > 0) ||
                !std::isfinite(beta_fast) || !std::isfinite(beta_slow)) {
            return false;
        }
        ggml_rope_yarn_corr_dims(head_width, n_ctx_orig, freq_base, beta_fast, beta_slow,
                               ggml_rope_get_truncate(rope), corr);
    }
    out = {
        static_cast<const float *>(input->data), static_cast<const float4 *>(mul->src[1]->data),
        static_cast<const int32_t *>(rope->src[1]->data), factors ? static_cast<const float *>(factors->data) : nullptr,
        static_cast<float4 *>(rope->data),
        int(norm->ne[1]), int(norm->ne[1] * norm->ne[2]),
        int64_t(input->nb[1] / sizeof(float)), int64_t(input->nb[2] / sizeof(float)), epsilon,
        powf(freq_base, -2.0f / head_width), freq_scale, ext_factor, attn_factor, corr[0], corr[1],
    };
    return true;
}

static inline bool independent(ggml_cgraph * graph, int first, int second) {
    const auto * output = graph->nodes[first + 2];
    const auto * norm = graph->nodes[second];
    const auto * mul = graph->nodes[second + 1];
    const auto * rope = graph->nodes[second + 2];
    return disjoint(output, norm->src[0]) && disjoint(output, mul->src[1]) &&
           disjoint(output, rope->src[1]) && (!rope->src[2] || disjoint(output, rope->src[2])) &&
           disjoint(output, rope);
}

} // namespace persistent

static inline int persist_qk(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int index) {
    if (!enabled("MUSE_38G_PERSIST") || ctx.device != 0 ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X ||
            !persistent::matches(graph, index)) {
        return 0;
    }
    const bool paired = persistent::matches(graph, index + 3) &&
                        std::strstr(graph->nodes[index + 1]->name, "Qcur_normed") &&
                        std::strstr(graph->nodes[index + 4]->name, "Kcur_normed") &&
                        persistent::independent(graph, index, index + 3) &&
                        persistent::independent(graph, index + 3, index);
    const int count = paired ? 6 : 3;
    for (int i = 1; i < count; ++i) {
        if (ggml_cuda_internal_async_reads(ctx, graph->nodes[index + i])) {
            return 0;
        }
    }

    persistent::qk_params q, k = {};
    if (!persistent::parameters(graph, index, q) ||
            (paired && !persistent::parameters(graph, index + 3, k))) {
        return 0;
    }
    const int rows_per_block = persistent::warps_per_block;
    const int blocks = std::min(ggml_cuda_info().devices[ctx.device].nsm,
                                (q.rows + k.rows + rows_per_block - 1) / rows_per_block);
    if (blocks <= 0) {
        return 0;
    }
    persistent::qk_norm_rope<<<blocks, rows_per_block * WARP_SIZE, 0, ctx.stream()>>>(q, k);
    CUDA_CHECK(cudaGetLastError());
    if (paired) {
        static const bool logged = [] {
            GGML_LOG_INFO("Muse 38g persistent paired Q/K RMSNorm and RoPE active\n");
            return true;
        }();
        (void) logged;
    }
    return count - 1;
}

} // namespace muse38g
