#pragma once

#include <cstdint>

struct ggml_backend;
struct ggml_tensor;

namespace muse38kn_sampling {

constexpr int max_rows = 16;
constexpr int max_k = 128;
constexpr int max_penalties = 128;
constexpr int max_suppressed = 128;
constexpr int max_vocab = 262144;

enum class stage : uint8_t { top_p, min_p, temperature };

struct options {
    int top_k = 0;
    int min_keep = 0;
    int num_stages = 0;
    stage stages[3]{};
    float top_p = 1.0f;
    float min_logit_delta = 0.0f;
    float temperature = 1.0f;
    float repeat = 1.0f;
    float frequency = 0.0f;
    float presence = 0.0f;
};

struct row_penalties {
    int32_t ids[max_penalties]{};
    uint8_t counts[max_penalties]{};
    int size = 0;
};

struct plan {
    options sampler;
    uint64_t key = 0;
    double uniform = 0.0;
    int32_t pos = 0;
    int width = 0;
    int feature = 20;
    int vocab = 0;
    int num_suppressed = 0;
    bool race = false;
    int32_t parent[max_rows]{};
    int32_t depth[max_rows]{};
    int32_t token[max_rows]{};
    int32_t suppressed[max_suppressed]{};
    row_penalties penalties[max_rows]{};
};

struct receipt {
    int count = 0;
    int32_t row[max_rows]{};
    int32_t token[max_rows]{};
};

struct candidate {
    float logit;
    int32_t id;
};

inline bool valid_plan(const plan & p) {
    const auto & s = p.sampler;
    if (p.width < 1 || p.width > max_rows || (p.width > 1 && !p.race) ||
            (p.feature != 16 && p.feature != 20) || (p.feature == 16 && p.width < 2) ||
            p.vocab <= s.top_k || p.vocab > max_vocab ||
            p.pos < 0 || p.pos > INT32_MAX - max_rows ||
            p.num_suppressed < 0 || p.num_suppressed > max_suppressed ||
            s.top_k < 1 || s.top_k > max_k || s.min_keep < 0 || s.min_keep > max_k ||
            s.num_stages < 0 || s.num_stages > 3 || !(p.uniform >= 0.0 && p.uniform < 1.0) ||
            p.parent[0] != -1 || p.depth[0] != 0) {
        return false;
    }
    for (int i = 0; i < p.num_suppressed; ++i) {
        if (p.suppressed[i] < 0 || p.suppressed[i] >= p.vocab) return false;
    }
    for (int i = 0; i < p.width; ++i) {
        if (i && (p.parent[i] < 0 || p.parent[i] >= i || p.depth[i] != p.depth[p.parent[i]] + 1 ||
                  p.token[i] < 0 || p.token[i] >= p.vocab)) return false;
        const auto & adjust = p.penalties[i];
        if (adjust.size < 0 || adjust.size > max_penalties) return false;
        for (int j = 0; j < adjust.size; ++j) {
            if (adjust.ids[j] < 0 || adjust.ids[j] >= p.vocab || !adjust.counts[j] ||
                    (j && adjust.ids[j] <= adjust.ids[j-1])) return false;
        }
    }
    return true;
}

inline bool valid_receipt(const plan & p, const receipt & answer) {
    if (answer.count < 1 || answer.count > p.width || answer.row[0] != 0) return false;
    for (int i = 0; i < answer.count; ++i) {
        const auto row = answer.row[i];
        const auto token = answer.token[i];
        if (row < 0 || row >= p.width || token < 0 || token >= p.vocab) return false;
        for (int j = 0; j < p.num_suppressed; ++j) {
            if (p.suppressed[j] == token) return false;
        }
        int child = -1;
        for (int j = row + 1; j < p.width; ++j) {
            if (p.parent[j] == row && p.token[j] == token) {
                child = j;
                break;
            }
        }
        if (i + 1 == answer.count ? child != -1 : child != answer.row[i+1]) return false;
    }
    return true;
}

using begin_fn = uint64_t (*)(const void *, const plan *);
using end_fn = void (*)(uint64_t);
using get_fn = bool (*)(uint64_t, receipt *);
using submit_fn = bool (*)(const void *, ggml_backend *, const ggml_tensor *);

} // namespace muse38kn_sampling
