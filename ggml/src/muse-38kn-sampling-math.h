#pragma once

#include "muse-38kn-sampling-wire.h"
#include <cfloat>
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define MUSE38KN_SAMPLE_HD __host__ __device__ inline
#else
#define MUSE38KN_SAMPLE_HD inline
#endif

namespace muse38kn_sampling {

MUSE38KN_SAMPLE_HD bool finite(float value) {
    return value >= -FLT_MAX && value <= FLT_MAX;
}
MUSE38KN_SAMPLE_HD float add(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
MUSE38KN_SAMPLE_HD float sub(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
MUSE38KN_SAMPLE_HD float mul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
MUSE38KN_SAMPLE_HD float div(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
MUSE38KN_SAMPLE_HD float exp_mass(float value) {
#if defined(__CUDA_ARCH__)
    return static_cast<float>(::exp(static_cast<double>(value)));
#else
    return ::expf(value);
#endif
}
MUSE38KN_SAMPLE_HD float penalize(float value, int count, const options & s) {
    const float scale = value <= 0.0f ? mul(value, s.repeat) : div(value, s.repeat);
    return sub(scale, add(mul(static_cast<float>(count), s.frequency), s.presence));
}
MUSE38KN_SAMPLE_HD uint64_t mix(uint64_t value) {
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}
MUSE38KN_SAMPLE_HD double race_draw(uint64_t key, int32_t pos, int32_t token) {
    const uint64_t counter = (uint64_t(uint32_t(pos)) << 32) | uint32_t(token);
    const uint64_t bits = mix(counter + key);
    return -::log((static_cast<double>(bits >> 12) + 0.5) * 0x1p-52);
}

// The rankings arrive sorted with the k+1th score present to detect cutoff
// ties. Replay the CPU stages in the configured order, using binary32 at each
// transform. Near an exp, CDF or race boundary use the ordinary sampler.
MUSE38KN_SAMPLE_HD int32_t choose(const candidate * top, const options & cfg,
                                bool race, uint64_t key, int32_t pos, double uniform) {
    int active = cfg.top_k;
    float scores[max_k];
    for (int j = 0; j < active; ++j) {
        if (top[j].id < 0 || !finite(top[j].logit) ||
                (top[j+1].id >= 0 && top[j].logit <= top[j+1].logit)) return -1;
        scores[j] = top[j].logit;
    }

    float mass[max_k];
    for (int s = 0; s < cfg.num_stages; ++s) {
        if (active <= 1) return top[0].id;
        switch (cfg.stages[s]) {
            case stage::temperature:
                for (int j = 0; j < active; ++j) {
                    scores[j] = div(scores[j], cfg.temperature);
                    if (!finite(scores[j])) return -1;
                }
                break;
            case stage::min_p: {
                const float threshold = add(scores[0], cfg.min_logit_delta);
                for (int j = 1; j < active; ++j) {
                    if (scores[j] < threshold && j >= cfg.min_keep) {
                        active = j;
                        break;
                    }
                }
                break;
            }
            case stage::top_p: {
                if (cfg.top_p >= 1.0f) break;
                float total = 0.0f;
                for (int j = 0; j < active; ++j) {
                    mass[j] = exp_mass(sub(scores[j], scores[0]));
                    total = add(total, mass[j]);
                }
                float sum = 0.0f;
                for (int j = 0; j < active; ++j) {
                    sum = add(sum, div(mass[j], total));
                    if (j + 1 < active && j + 1 >= cfg.min_keep) {
                        if (::fabsf(sub(sum, cfg.top_p)) <= 8.0e-6f) return -1;
                        if (sum >= cfg.top_p) {
                            active = j + 1;
                            break;
                        }
                    }
                }
                break;
            }
        }
    }

    if (active <= 1) return top[0].id;
    double total = 0.0;
    for (int j = 0; j < active; ++j) {
        mass[j] = exp_mass(sub(scores[j], scores[0]));
        total += mass[j];
    }
    if (race) {
        double best = DBL_MAX;
        double second = DBL_MAX;
        int32_t winner = -1;
        for (int j = 0; j < active; ++j) {
            const float probability = static_cast<float>(static_cast<double>(mass[j]) / total);
            if (!(probability > 0.0f)) continue;
            const double rank = race_draw(key, pos, top[j].id) / probability;
            if (rank < best) {
                second = best;
                best = rank;
                winner = top[j].id;
            } else if (rank < second) {
                second = rank;
            }
        }
        return second - best > second * 8.0e-6 ? winner : -1;
    }

    double sum = 0.0;
    const double cutoff = total * uniform;
    for (int j = 0; j < active; ++j) {
        sum += mass[j];
        if (j + 1 < active && ::fabs(sum - cutoff) <= total * 8.0e-6) return -1;
        if (sum >= cutoff) return top[j].id;
    }
    return -1;
}

MUSE38KN_SAMPLE_HD void walk(const plan & p, const int32_t * row_samples, receipt & answer) {
    answer.count = 0;
    int row = 0;
    while (answer.count < p.width) {
        const int32_t next = row_samples[row];
        if (next < 0 || next >= p.vocab) break;
        answer.row[answer.count] = row;
        answer.token[answer.count++] = next;
        int child = -1;
        for (int j = row + 1; j < p.width; ++j) {
            if (p.parent[j] == row && p.token[j] == next) {
                child = j;
                break;
            }
        }
        if (child < 0) return;
        row = child;
    }

    // Incomplete receipts must leave the sampler and KV state unchanged.
    answer.count = 0;
}

} // namespace muse38kn_sampling

#undef MUSE38KN_SAMPLE_HD
