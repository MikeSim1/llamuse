#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace muse38j {

inline bool tree_flag(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline bool tree_enabled() {
    static const bool enabled = tree_flag("MUSE_38J");
    return enabled;
}

inline bool tree_budget_enabled() {
    static const bool enabled = tree_enabled() && tree_flag("MUSE_38J_BUDGET");
    return enabled;
}

inline bool tree_validate_enabled() {
    static const bool enabled = tree_enabled() && tree_flag("MUSE_38J_VALIDATE");
    return enabled;
}

inline bool tree_trace_enabled() {
    static const bool enabled = tree_validate_enabled() || tree_flag("MUSE_38J_TRACE");
    return enabled;
}

struct tree_shape {
    int rows;
    int leaf_cap;
};

inline constexpr std::array<tree_shape, 4> tree_shapes = {{{8, 4}, {8, 2}, {16, 8}, {16, 4}}};

struct tree_budget {
    struct calibration {
        double verifier_us;
        double correction;
    };

    // Index the timing by populated context and by the generation phase.
    static int region(int64_t tokens, bool reasoning) {
        const int band = tokens <= 8192 ? 0 : tokens <= 32768 ? 1 : tokens <= 131072 ? 2 :
                         tokens <= 262144 ? 3 : tokens <= 524288 ? 4 : 5;
        return 2 * band + int(reasoning);
    }

    // A forced probe precedes prediction so cold rounds build one tree.
    // Return -1 when the caller should compare current-lattice predictions.
    int probe(int region, int lattice_rows) {
        auto & cell = regions[region];
        const unsigned round = ++cell.rounds[lattice_rows == 16];
        // Warm the wide reference without preferring a particular topology
        // once its cost and commit observations are available.
        for (int i : {2, 0, 3, 1}) {
            auto & cost = cell.costs[i];
            if (lattice_rows >= tree_shapes[i].rows && cost.samples < 3 && cost.probes < 6) {
                ++cost.probes;
                return i;
            }
        }
        return round % 16 == 0 ? int((round / 16 - 1) % (lattice_rows == 16 ? 4 : 2)) : -1;
    }

    double rate(int region, int shape, double expected, int max_commits, int64_t draft_us = 0) const {
        const auto cost = coefficients(region, shape, draft_us);
        if (!(cost.verifier_us > 0.) || !(expected >= 1.) || max_commits < 1) return 0.;
        const double calibrated = std::clamp(expected + cost.correction, 1., double(max_commits));
        return calibrated / cost.verifier_us;
    }

    calibration coefficients(int region, int shape, int64_t draft_us = 0) const {
        const auto & cost = regions[region].costs[shape];
        const double elapsed = cost.samples ? cost.verifier_us + double(std::max<int64_t>(0, draft_us)) : 0.;
        return {elapsed, cost.commits - cost.expected};
    }

    void observe(int region, int shape, int64_t verifier_us, int committed, double expected, int max_commits,
                 bool censored = false) {
        if (censored || verifier_us <= 0 || committed < 1 || committed > max_commits ||
                !(expected >= 1.) || !std::isfinite(expected)) return;
        auto & cost = regions[region].costs[shape];
        const double weight = cost.samples ? 0.125 : 1.;
        cost.verifier_us += weight * (double(verifier_us) - cost.verifier_us);
        cost.commits += weight * (committed - cost.commits);
        cost.expected += weight * (expected - cost.expected);
        if (cost.samples < 32) ++cost.samples;
    }

private:
    struct observation {
        unsigned samples = 0;
        unsigned probes = 0;
        double verifier_us = 0.;
        double commits = 0.;
        double expected = 0.;
    };

    struct region_state {
        unsigned rounds[2] = {};
        std::array<observation, tree_shapes.size()> costs{};
    };

    std::array<region_state, 12> regions{};
};

class fork_history;
class recycle_cache;

struct tree_round {
    tree_budget * budget = nullptr;
    int64_t context_tokens = 0;
    bool reasoning = false;
    const std::vector<int32_t> * second = nullptr;
    const fork_history * fork = nullptr;
    const recycle_cache * recycle = nullptr;
    int remaining = -1;
    const void * draft_context = nullptr;
    int64_t draft_us = 0;
};

} // namespace muse38j
