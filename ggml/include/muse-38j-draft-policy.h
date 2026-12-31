#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace muse38j::draft {

// Spend the second pass on early, close forks. A fork late in the path
// leaves too few slots to verify an alternate continuation at width 8.
inline bool uncertain_fork(const float * lattice, int stride, int top_k, int width) {
    if (!lattice || top_k < 2 || stride < top_k * (top_k + 1) || width < 2) return false;
    constexpr float max_logit_gap = 0.5f;
    int previous = 0;
    for (int row = 1; row <= std::min(width - 1, 4); ++row) {
        const float * scores = lattice + std::size_t(row) * stride + top_k + previous * top_k;
        const int best = int(std::max_element(scores, scores + top_k) - scores);
        if (!std::isfinite(scores[best])) return false;
        for (int k = 0; k < top_k; ++k) {
            if (k != best && std::isfinite(scores[k]) && scores[best] - scores[k] <= max_logit_gap) {
                return true;
            }
        }
        previous = best;
    }
    return false;
}

template<typename Token>
bool greedy_token(const float * row, int top_k, int & previous, float min_probability,
        int vocab_size, Token & result) {
    const float * scores = row + top_k + previous * top_k;
    const int best = int(std::max_element(scores, scores + top_k) - scores);
    if (!std::isfinite(scores[best]) || !(row[best] >= 0.f && row[best] < float(vocab_size))) return false;
    if (min_probability > 0.f) {
        float sum = 0.f;
        for (int k = 0; k < top_k; ++k) {
            sum += std::exp(scores[k] - scores[best]);
        }
        if (!(1.f / sum >= min_probability)) return false;
    }
    result = Token(row[best]);
    previous = best;
    return true;
}

template<typename Tokens>
bool distinct_path(const Tokens & main, const Tokens & alternate) {
    const auto mismatch = std::mismatch(main.begin(), main.end(), alternate.begin(), alternate.end());
    return mismatch.first != main.end() && mismatch.second != alternate.end();
}

} // namespace muse38j::draft
