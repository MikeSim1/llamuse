#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define MUSE_38J_TREE_HD __host__ __device__
#else
#define MUSE_38J_TREE_HD
#endif

namespace muse38j_tree_score {

constexpr int max_candidates = 64;

MUSE_38J_TREE_HD inline double max(double a, double b) { return a > b ? a : b; }
MUSE_38J_TREE_HD inline double min(double a, double b) { return a < b ? a : b; }

MUSE_38J_TREE_HD inline bool finite(double value) {
#ifdef __CUDA_ARCH__
    return isfinite(value);
#else
    return std::isfinite(value);
#endif
}

MUSE_38J_TREE_HD inline double estimate(const float * logits, int count, int depth, double * value) {
    if (count < 1 || count > max_candidates || depth < 1) return 0;
    double peak = logits[0];
    for (int j = 0; j < count; ++j) {
        if (!finite(logits[j])) return 0;
        peak = max(peak, logits[j]);
    }

    double diff[max_candidates];
    double relative[max_candidates];
    double total = 0;
    for (int j = 0; j < count; ++j) {
        diff[j] = max(-14.0, double(logits[j]) - peak);
        relative[j] = exp(diff[j]);
        total += relative[j];
    }
    const double normal = log(total);
    double entropy = 0;
    for (int j = 0; j < count; ++j) {
        relative[j] /= total;
        entropy -= relative[j] * (diff[j] - normal);
    }
    const double h = 0.5 * entropy;
    const double d = min(5.0, depth - 1.0) / 3.0;
    const double base = 1.41758072 - 0.47319712 * d - 2.07888403 * h + 2.0474348 / total;
    const double slope = 0.6618339 + 0.02143523 * d + 0.24501909 * h;
    double sum = 1;
    for (int j = 0; j < count; ++j) {
        const double score = base + slope * diff[j] + 0.52861937 * relative[j] +
            0.25902624 * (diff[j] == 0) - 0.33548524 * max(-2.0, diff[j]);
        value[j] = exp(min(40.0, max(-40.0, score)));
        sum += value[j];
    }
    return sum;
}

} // namespace muse38j_tree_score
