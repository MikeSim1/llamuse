#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace muse_draft {

// The lattice has 16 candidates per position. Each row contains the
// candidate ids followed by one conditional score row per predecessor.
struct budget_prediction {
    std::array<double, 4> commits{};
};

inline budget_prediction predict_budget(const float * lattice, int stride, int rows, int maximum, float temperature) {
    static constexpr int candidates = 16;
    static constexpr int max_width = 32;
    if (!lattice || (rows != 8 && rows != 16) ||
            (maximum != 8 && maximum != 16 && maximum != 24 && maximum != 32) ||
            stride < candidates * (candidates + 1) || stride > 65536 ||
            !std::isfinite(temperature) || temperature < 0.f) {
        return {};
    }
    const double scale = temperature > 0.f ? double(temperature) : 1.0;
    struct edge {
        double reach;
        int parent;
        int candidate;
        int depth;
    };
    // Approximate the expected prefix length by adding the probability
    // mass of each selected node. The unlisted vocabulary keeps mass too.
    const auto expected = [&](int width) {
        std::array<edge, (max_width - 1) * candidates> frontier;
        std::array<bool, max_width> expanded{};
        edge current{1.0, 0, 0, 0};
        int count = 0;
        int leaves = 1;
        double commits = 1.0;
        for (int node = 1; node < width; ++node) {
            const int depth = current.depth + 1;
            if (depth < std::min(width, rows)) {
                const float * scores = lattice + depth * stride + candidates * (1 + current.candidate);
                double peak = scores[0];
                for (int j = 0; j < candidates; ++j) {
                    if (!std::isfinite(scores[j])) return 0.0;
                    peak = std::max(peak, double(scores[j]));
                }
                std::array<double, candidates> mass;
                double total = 0.25;
                for (int j = 0; j < candidates; ++j) {
                    mass[j] = std::exp(std::max(-20., (scores[j] - peak) / scale));
                    total += mass[j];
                }
                for (int j = 0; j < candidates; ++j) {
                    frontier[count++] = {current.reach * mass[j] / total, node - 1, j, depth};
                }
            }
            int best = -1;
            for (int j = 0; j < count; ++j) {
                if (leaves >= width / 2 && expanded[frontier[j].parent]) continue;
                if (best < 0 || frontier[j].reach > frontier[best].reach) best = j;
            }
            if (best < 0) break;
            current = frontier[best];
            frontier[best] = frontier[--count];
            leaves += expanded[current.parent];
            expanded[current.parent] = true;
            commits += current.reach;
        }
        return commits;
    };
    budget_prediction result;
    for (int width = 8; width <= (rows == 8 ? 8 : maximum); width += 8) {
        result.commits[width / 8 - 1] = expected(width);
    }
    return result;
}

struct verifier_budget {
    int proposal_depth(int legacy, int64_t tokens, int remaining) {
        if (tokens < 0 || remaining < 7 || (legacy != 3 && legacy != 7 && legacy != 15)) {
            return legacy;
        }
        const int region = context_region(tokens);
        const uint64_t round = ++draft_rounds[region];
        // The legacy controller already observes repeated low acceptance and
        // tests whether 3 proposals actually cost less than the grouped path.
        if (legacy == 3) return round % 16 == 0 ? 7 : 3;
        if (remaining < 15) return 7;

        const auto & narrow = draft_costs[region][0];
        const auto & wide = draft_costs[region][1];
        // Cold and periodic probes use only previous rounds, never the
        // current draft draw or target sample.
        if (round % 16 == 0 && narrow.samples >= 4) return 15;
        if (round % 16 == 8 && wide.samples >= 4) return 7;
        if (narrow.samples < 4 || wide.samples < 4) {
            return legacy;
        }
        const double narrow_rate = narrow.commits / narrow.total_us;
        const double wide_rate = wide.commits / wide.total_us;
        if (wide_rate > 1.04 * narrow_rate) return 15;
        if (narrow_rate > 1.04 * wide_rate) return 7;
        return legacy;
    }

    struct statistics {
        unsigned samples = 0;
        unsigned calibrated = 0;
        double target_us = 0.0;
        double correction = 0.0;

        void observe(int64_t elapsed, int commits, double predicted) {
            if (samples == 0) target_us = double(elapsed);
            else target_us += 0.125 * (double(elapsed) - target_us);
            if (samples < 16) ++samples;
            if (predicted > 0.0) {
                const double error = commits - predicted;
                if (calibrated == 0) correction = error;
                else correction += 0.125 * (error - correction);
                if (calibrated < 16) ++calibrated;
            }
        }
    };

    int begin_width(int proposals, int64_t tokens, int64_t drafted_at, int64_t draft_us,
                    const float * lattice, int stride, float temperature, int maximum, bool adaptive) {
        pending = {};
        if (proposals != 7 && proposals != 15) return 0;
        const int ordinary = proposals + 1;
        if (drafted_at <= 0 || draft_us < 0 || tokens < 0) return ordinary;
        const int region = context_region(tokens);
        const auto prediction = predict_budget(lattice, stride, ordinary, maximum, temperature);
        int selected = maximum == 8 ? 0 : ordinary / 8 - 1;
        auto & costs = timings[region];
        if (adaptive && ordinary == 16 && prediction.commits[0] >= 1.0 && prediction.commits[1] >= 1.0) {
            ++rounds[region];
            selected = choose(prediction, costs, rounds[region], draft_us);
        }
        const int width = 8 * (selected + 1);
        pending = {drafted_at, draft_us, region, ordinary, width, prediction.commits[selected]};
        return width;
    }

    void reset_round() { pending = {}; }

    void finish_width(int width, int commits, int64_t finished_at) {
        const auto round = pending;
        reset_round();
        if (!round.start || finished_at <= round.start || finished_at - round.start > 5'000'000 ||
                width != round.width || commits < 1 || commits > std::min(round.width, 16)) {
            return;
        }
        const int64_t verifier_us = finished_at - round.start;
        timings[round.region][width / 8 - 1].observe(verifier_us, commits, round.predicted);
        if (round.draft_us < 5'000'000) {
            draft_costs[round.region][round.draft_width == 16].observe(
                    round.draft_us + verifier_us, commits);
        }
    }

private:
    static int context_region(int64_t tokens) {
        return tokens > 524288 ? 3 : tokens > 262144 ? 2 : tokens > 65536 ? 1 : 0;
    }

    struct draft_statistics {
        unsigned samples = 0;
        double total_us = 0.0;
        double commits = 0.0;

        void observe(int64_t elapsed, int committed) {
            const double weight = samples ? 0.125 : 1.0;
            total_us += weight * (double(elapsed) - total_us);
            commits += weight * (double(committed) - commits);
            if (samples < 16) ++samples;
        }
    };

    static int choose(const budget_prediction & prediction, const std::array<statistics, 4> & costs,
                      uint64_t rounds, int64_t draft_us) {
        // Sample 8 rows during wide-only stretches, including cold starts.
        if (costs[1].samples < 4) return 1;
        if (costs[0].samples < 4) return 0;
        // Keep the 16-row reference current. Explore larger shapes only if the
        // lattice predicts useful alternatives and only on infrequent trials.
        if (rounds % 16 == 0) return 1;
        if (rounds % 8 == 0) {
            const int trial = (rounds / 16) % 2 == 0 ? 2 : 3;
            if (prediction.commits[trial] > 1.04 * prediction.commits[1]) return trial;
            if (trial == 3 && prediction.commits[2] > 1.04 * prediction.commits[1]) return 2;
        }
        const auto duration = [&](int candidate) { return draft_us + costs[candidate].target_us; };
        const auto commits = [&](int candidate) {
            return std::clamp(prediction.commits[candidate] + costs[candidate].correction,
                              1.0, double(std::min(8 * (candidate + 1), 16)));
        };
        // The larger width must earn back its execution cost with useful tokens.
        int best = 1;
        for (int candidate : {0, 2, 3}) {
            if (costs[candidate].samples < 4 || prediction.commits[candidate] < 1.0) continue;
            if (commits(candidate) * duration(best) > 1.04 * commits(best) * duration(candidate)) {
                best = candidate;
            }
        }
        return best;
    }

    struct round_state {
        int64_t start = 0;
        int64_t draft_us = 0;
        int region = 0;
        int draft_width = 0;
        int width = 0;
        double predicted = 0.0;
    };
    round_state pending;
    std::array<std::array<statistics, 4>, 4> timings{};
    std::array<uint64_t, 4> rounds{};
    std::array<std::array<draft_statistics, 2>, 4> draft_costs{};
    std::array<uint64_t, 4> draft_rounds{};
};

} // namespace muse_draft
