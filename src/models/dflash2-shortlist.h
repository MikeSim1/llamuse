#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace muse_shortlist {

constexpr int width = 64;
constexpr int selected = 16;

struct settings {
    std::uint64_t key = 0;
    std::uint32_t position = 0;
    float temperature = 0.0f;
    int keep = selected;

    bool enabled() const {
        return std::isfinite(temperature) && temperature > 0.0f && keep >= 1 && keep < selected;
    }
};

inline std::uint64_t mix(std::uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

inline double exponential_draw(std::uint64_t key, std::uint32_t pos, std::int32_t token) {
    const std::uint64_t counter = (std::uint64_t(pos) << 32) | std::uint32_t(token);
    const auto bits = mix(counter + key);
    const double uniform = ((bits >> 12) + 0.5) * 0x1p-52;
    return -std::log(uniform);
}

inline void choose(const std::int32_t * ids, const float * logits, settings config, int depth,
                   float * result_ids, float * result_logits, int result_count = selected) {
    struct candidate {
        int index;
        double score;
    };
    std::array<candidate, width> options;
    const auto compare = [&](const candidate & a, const candidate & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return ids[a.index] < ids[b.index];
    };
    for (int i = 0; i < width; ++i) {
        options[i] = {i, std::isnan(logits[i]) ? -std::numeric_limits<double>::infinity() : logits[i]};
    }
    const bool sampled = depth > 0 && config.enabled();
    const int keep = sampled ? config.keep : selected;

    // GPU top-k need not return its candidates in rank order.
    std::partial_sort(options.begin(), options.begin() + keep, options.end(), compare);
    if (sampled) {
        const double inv_temp = 1.0 / config.temperature;
        const auto pos = config.position + std::uint32_t(depth - 1);
        for (auto it = options.begin() + keep; it != options.end(); ++it) {
            it->score = it->score * inv_temp - std::log(exponential_draw(config.key, pos, ids[it->index]));
        }
        std::partial_sort(options.begin() + keep, options.begin() + selected, options.end(), compare);
    }

    for (int i = 0; i < result_count; ++i) {
        const auto index = options[i].index;
        result_ids[i] = static_cast<float>(ids[index]);
        result_logits[i] = logits[index];
    }
}

} // namespace muse_shortlist
