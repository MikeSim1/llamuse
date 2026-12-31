#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace muse38kn::tune {
enum class route : unsigned { parent, four_warps, staged };

struct kernel {
    route path;
    int warps;
    int resident_blocks;
    int registers;
    std::size_t local_bytes;
    std::size_t shared_bytes;
};

struct shape {
    int k;
    int m;
    int n;
    int panels;
};

inline int shape_index(shape key) {
    if (key.n < 2 || key.n > 256 || key.panels < 1 || key.panels > 4) return -1;
    constexpr int inputs[] = {4096, 6656, 19968};
    constexpr int outputs[] = {4096, 6656, 19968, 202048};
    for (int k = 0; k < 3; ++k) {
        if (key.k != inputs[k]) continue;
        for (int m = 0; m < 4; ++m) {
            if (key.m == outputs[m]) return 4*k + m;
        }
    }
    return -1;
}

inline std::int64_t wave_count(shape key, int sm_count, kernel config) {
    if (sm_count <= 0 || config.warps <= 0 || config.resident_blocks <= 0 ||
            key.m <= 0 || key.m % (16*config.warps) || key.n <= 0 || key.panels <= 0 ||
            (key.n > 16 && key.n % (8*key.panels))) return 0;
    const std::int64_t grid = key.m/(16*config.warps) *
        (key.n <= 16 ? std::int64_t{1} : key.n/(8*key.panels));
    const std::int64_t slots = std::int64_t{sm_count} * config.resident_blocks;
    return (grid + slots - 1) / slots;
}

// Compare the actual compiled kernels. Preserve the parent on ambiguous
// configurations and never increase the compiler-reported local stack.
inline route choose(shape key, int sm_count, std::size_t max_shared,
                    const std::array<kernel, 3> & options, bool try_wide, bool try_staged) {
    if (shape_index(key) < 0) return route::parent;
    auto best = options[0];
    auto waves = wave_count(key, sm_count, best);
    if (!waves || best.path != route::parent || best.registers <= 0) return route::parent;
    for (std::size_t i = 1; i < options.size(); ++i) {
        const auto next = options[i];
        if ((next.path != route::four_warps && next.path != route::staged) ||
                (next.path == route::four_warps && !try_wide) ||
                (next.path == route::staged && !try_staged) ||
                next.local_bytes > options[0].local_bytes || next.shared_bytes > max_shared ||
                next.registers <= 0) continue;
        const auto next_waves = wave_count(key, sm_count, next);
        if (!next_waves) continue;
        const int active = next.resident_blocks*next.warps;
        const int best_active = best.resident_blocks*best.warps;
        const bool better = next_waves < waves && active >= best_active;
        const bool same_waves = next_waves == waves && active >= best_active;
        const bool less_scratch = next.local_bytes < best.local_bytes;
        const bool same_scratch = next.local_bytes == best.local_bytes;
        // The staged variant hoists address division out of the copy loop.
        const bool same_geometry = next.warps == best.warps && next.registers <= best.registers;
        if (better || (same_waves && (less_scratch ||
                (same_scratch && next.path == route::staged && same_geometry)))) {
            best = next;
            waves = next_waves;
        }
    }
    return best.path;
}

constexpr unsigned route_bit(route path) {
    return 1u << static_cast<unsigned>(path);
}

inline unsigned live_candidates(shape key, int sm_count, std::size_t max_shared,
        const std::array<kernel,3> & options, route resource, bool try_wide, bool try_staged) {
    if (shape_index(key) < 0 || options[0].path != route::parent ||
            options[0].registers <= 0 || !wave_count(key, sm_count, options[0])) return 0;
    const unsigned reference = static_cast<unsigned>(resource);
    if (reference >= options.size() || options[reference].path != resource) return 0;
    const auto & base = options[reference];
    const auto base_waves = wave_count(key, sm_count, base);
    const int base_warps = base.resident_blocks*base.warps;
    if (!base_waves) return 0;

    unsigned eligible = route_bit(resource);
    for (unsigned i = 0; i < options.size(); ++i) {
        const auto & next = options[i];
        if (static_cast<unsigned>(next.path) != i ||
                (next.path == route::four_warps && !try_wide) ||
                (next.path == route::staged && !try_staged) ||
                next.registers <= 0 || next.local_bytes > options[0].local_bytes ||
                next.shared_bytes > max_shared || 2*next.resident_blocks*next.warps < base_warps) continue;
        const auto waves = wave_count(key, sm_count, next);
        if (waves && waves <= 2*base_waves) eligible |= route_bit(next.path);
    }
    return eligible;
}

struct live_trial {
    static constexpr int sample_limit = 5;
    static constexpr int attempt_limit = 7;
    static constexpr int min_samples = 3;
    struct result {
        route path;
        bool sample;
    };
    struct timings {
        std::array<float, sample_limit> sorted{};
        int samples = 0;
        int attempts = 0;

        float median() const {
            if (!samples) return 0.0f;
            const int mid = samples / 2;
            return samples % 2 ? sorted[mid] : 0.5f*(sorted[mid - 1] + sorted[mid]);
        }
    };
    std::array<timings,3> results{};

    result next(route resource, unsigned legal) const {
        const unsigned start = static_cast<unsigned>(resource);
        int least_attempts = attempt_limit;
        result trial{resource, false};
        for (unsigned j = 0; j < results.size(); ++j) {
            const unsigned i = (start + j) % results.size();
            const auto path = static_cast<route>(i);
            const auto & sample = results[i];
            if (!(legal & route_bit(path)) || sample.samples >= sample_limit ||
                    sample.attempts >= least_attempts) continue;
            least_attempts = sample.attempts;
            trial = {path, true};
        }
        if (trial.sample || results[start].samples < min_samples) return trial;

        const float baseline = results[start].median();
        float fastest = baseline;
        for (unsigned i = 0; i < results.size(); ++i) {
            const auto path = static_cast<route>(i);
            if (!(legal & route_bit(path)) || results[i].samples < min_samples) continue;
            const float ms = results[i].median();
            // Events have finite resolution. Require both a relative and an absolute win.
            if (ms < fastest && ms < 0.95f*baseline && baseline - ms > 0.002f) {
                fastest = ms;
                trial.path = path;
            }
        }
        return trial;
    }

    void observe(route path, float ms) {
        auto & samples = results[static_cast<unsigned>(path)];
        if (samples.samples >= sample_limit || samples.attempts >= attempt_limit) return;
        ++samples.attempts;
        if (!(ms > 0.0f) || !std::isfinite(ms)) return;
        int i = samples.samples++;
        while (i > 0 && ms < samples.sorted[i - 1]) {
            samples.sorted[i] = samples.sorted[i - 1];
            --i;
        }
        samples.sorted[i] = ms;
    }
};
} // namespace muse38kn::tune
