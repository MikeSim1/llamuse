#pragma once

#include "ggml-backend.h"
#include "muse-38j-pool.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace muse38j_pool {

inline bool dflash2_host_score_weight(const ggml_tensor * weight) {
    return weight && weight->buffer && ggml_is_contiguous(weight) &&
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(weight->buffer)) &&
        (weight->type == GGML_TYPE_F32 || ggml_get_type_traits(weight->type)->to_float != nullptr);
}

inline void dflash2_host_score_row(const ggml_tensor * weight, int id, float * dst) {
    GGML_ASSERT(id >= 0 && id < weight->ne[1]);
    const char * source = static_cast<const char *>(weight->data) + id * weight->nb[1];
    if (weight->type == GGML_TYPE_F32) {
        std::memcpy(dst, source, weight->nb[1]);
    } else {
        ggml_get_type_traits(weight->type)->to_float(source, dst, weight->ne[0]);
    }
}

inline void dflash2_pool_scores_host(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * narrow = static_cast<const float *>(dst->src[0]->data);
    const auto * shortlist = static_cast<const float *>(dst->src[1]->data);
    const auto * gate = static_cast<const float *>(dst->src[2]->data);
    const auto * anchor = static_cast<const int32_t *>(dst->src[3]->data);
    const auto * previous = dst->src[4];
    const auto * next = dst->src[5];
    const int rank = static_cast<int>(next->ne[0]);
    float cap;
    std::memcpy(&cap, dst->op_params + GGML_INTERNAL_OP_PARAMS, sizeof(cap));
    const float inv_cap = cap > 0.0f ? 1.0f / cap : 0.0f;

    std::vector<float> successors;
    std::vector<float> condition;
    for (int row = ith; row < dst->ne[1]; row += nth) {
        auto * out = static_cast<float *>(dst->data) + row * dst->ne[0];
        std::fill_n(out, dst->ne[0], 0.0f);
        if (row == 0) {
            out[marker_offset] = active_marker;
            continue;
        }

        const auto * original = narrow + row * narrow_values;
        std::copy_n(original, narrow_values, out);
        const auto * ids = shortlist + row * shortlist_values;
        const auto * previous_ids = ids - shortlist_values;
        const int width = ids[2 * wide_width] == 1.0f ? wide_width : narrow_width;
        const int predecessors = row == 1 ? 1 :
            (previous_ids[2 * wide_width] == 1.0f ? wide_width : narrow_width);
        const float marker = row_marker(width, predecessors);
        if (marker == 0.0f) {
            continue;
        }

        out[marker_offset] = marker;
        std::copy_n(ids, width, out + narrow_values);
        auto * scores = out + narrow_values + width;
        const auto * gate_row = gate + row * rank;
        successors.resize(width * rank);
        condition.resize(rank);
        for (int cand = 0; cand < width; ++cand) {
            dflash2_host_score_row(next, int(ids[cand]), successors.data() + cand * rank);
        }
        for (int pred = 0; pred < predecessors; ++pred) {
            if (pred < narrow_width) {
                std::copy_n(original + narrow_width + pred * narrow_width, narrow_width, scores);
            }
            const int first_extra = pred < narrow_width ? narrow_width : 0;
            if (first_extra < width) {
                const int id = row == 1 ? anchor[0] : int(previous_ids[pred]);
                dflash2_host_score_row(previous, id, condition.data());
                for (int k = 0; k < rank; ++k) {
                    condition[k] *= gate_row[k];
                }
                for (int cand = first_extra; cand < width; ++cand) {
                    const auto * successor = successors.data() + cand * rank;
                    float dot = 0.0f;
                    for (int k = 0; k < rank; ++k) {
                        dot += successor[k] * condition[k];
                    }
                    const float score = dot + ids[wide_width + cand];
                    scores[cand] = cap > 0.0f ? cap * std::tanh(score * inv_cap) : score;
                }
            }
            scores += width;
        }
    }
}

} // namespace muse38j_pool
