#pragma once

#include <cmath>
#include <limits>

#if defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
#include <immintrin.h>
#endif

namespace muse_logits {

inline int unique_max_scalar(const float * logits, int count) {
    float best = -std::numeric_limits<float>::infinity();
    int index = -1;
    for (int i = 0; i < count; ++i) {
        const float score = logits[i];
        if (!std::isfinite(score)) {
            return -1;
        }
        if (score > best) {
            best = score;
            index = i;
        } else if (score == best) {
            index = -1;
        }
    }
    return index;
}

#if defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
inline int unique_max_avx2(const float * logits, int count) {
    __m256 maxima = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 invalid = _mm256_setzero_ps();
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 finite_limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    const int aligned = count - count % 8;
    for (int i = 0; i < aligned; i += 8) {
        const __m256 scores = _mm256_loadu_ps(logits + i);
        const __m256 magnitudes = _mm256_andnot_ps(sign, scores);
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(magnitudes, finite_limit, _CMP_NLE_UQ));
        maxima = _mm256_max_ps(maxima, scores);
    }
    if (_mm256_movemask_ps(invalid)) {
        return -1;
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, maxima);
    float best = lanes[0];
    for (int lane = 1; lane < 8; ++lane) {
        if (lanes[lane] > best) {
            best = lanes[lane];
        }
    }
    for (int i = aligned; i < count; ++i) {
        if (!std::isfinite(logits[i])) {
            return -1;
        }
        if (logits[i] > best) {
            best = logits[i];
        }
    }
    int index = -1;
    const __m256 needle = _mm256_set1_ps(best);
    for (int i = 0; i < aligned; i += 8) {
        const unsigned hits = _mm256_movemask_ps(
                _mm256_cmp_ps(_mm256_loadu_ps(logits + i), needle, _CMP_EQ_OQ));
        if (!hits) {
            continue;
        }
        if (index >= 0 || (hits & (hits - 1))) {
            return -1;
        }
        unsigned long lane = 0;
        _BitScanForward(&lane, hits);
        index = i + (int) lane;
    }
    for (int i = aligned; i < count; ++i) {
        if (logits[i] == best) {
            if (index >= 0) {
                return -1;
            }
            index = i;
        }
    }
    return index;
}
#endif

} // namespace muse_logits
