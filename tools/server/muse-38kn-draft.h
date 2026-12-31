#pragma once

#include "../../common/common.h"
#include "../../ggml/src/muse-38kn.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace muse38kn {

enum proposal_feature : unsigned {
    proposal_pool = 1u << 0,
    proposal_fork = 1u << 1,
    proposal_recycle = 1u << 2,
    proposal_second = 1u << 3,
};

struct draft_choice {
    int depth = 0;
    unsigned features = 0;
    int region = -1;
    int arm = -1;
    bool acquire_recycle = false;
};

struct round_sample {
    // Sample paired commit counts and latency, so long rounds are weighted by time.
    double tokens = 0;
    double usec = 0;
    int64_t last = 0;
    unsigned count = 0;

    void observe(int committed, int64_t elapsed_us, int64_t ordinal) {
        if (committed < 1 || elapsed_us < 1) return;
        const double alpha = count < 4 ? 1.0 / (count + 1) : 0.25;
        usec += alpha * (double(elapsed_us) - usec);
        tokens += alpha * (double(committed) - tokens);
        last = ordinal;
        count = std::min(32u, count + 1);
    }

    double rate() const { return count ? tokens / usec : 0.; }
};

class round_scheduler {
    static constexpr unsigned tree_features = proposal_fork | proposal_recycle;
    static constexpr unsigned primary_features = tree_features | proposal_pool;
    static constexpr std::array<unsigned, 5> profiles = {0, tree_features, proposal_pool,
                                                         primary_features, primary_features | proposal_second};
    static constexpr int actions = int(2 * profiles.size());

    struct cell {
        std::array<round_sample, actions> samples{};
        int64_t ordinal = 0;
        int last_arm = -1;
    };
    std::array<cell, 12> cells{};

public:
    static int region_for(int64_t populated_tokens, bool reasoning) {
        const int band = populated_tokens <= 8192 ? 0 : populated_tokens <= 32768 ? 1 :
                         populated_tokens <= 131072 ? 2 : populated_tokens <= 262144 ? 3 :
                         populated_tokens <= 524288 ? 4 : 5;
        return 2 * band + int(reasoning);
    }

    draft_choice choose(int64_t populated_tokens, bool reasoning, int limit, int baseline_depth,
                        unsigned available, bool adapt_depth, bool adapt_features) {
        draft_choice choice{baseline_depth, available};
        const int max_depth = limit >= 15 ? 15 : limit >= 7 ? 7 : 0;
        if ((!adapt_depth && !adapt_features) || max_depth == 0) return choice;
        if (!adapt_depth && baseline_depth != 7 && baseline_depth != 15) return choice;
        const int region = region_for(populated_tokens, reasoning);
        auto & state = cells[region];
        const int64_t ordinal = ++state.ordinal;
        const int preferred_depth = max_depth < 15 || baseline_depth <= 7 ? 7 : 15;
        int economy = -1;
        int best = -1;
        int probe = -1;
        int64_t best_probe_priority = 0;
        std::array<bool, actions> active{};
        for (int profile = 0; profile < int(profiles.size()); ++profile) {
            const auto enabled_profile = profiles[profile] & available;
            if (adapt_features) {
                // A missing feature can make two profiles identical in this request.
                bool duplicate = false;
                for (int prior = 0; prior < profile; ++prior) {
                    duplicate |= (profiles[prior] & available) == enabled_profile;
                }
                if (duplicate) continue;
            } else if (profile != int(profiles.size()) - 1) {
                continue;
            }
            for (int width = 0; width < 2; ++width) {
                const int depth = width ? 15 : 7;
                if (depth > max_depth || (!adapt_depth && depth != baseline_depth)) continue;
                const int arm = 2 * profile + width;
                active[arm] = true;
                if (economy < 0 || (profile == economy / 2 && depth == preferred_depth)) economy = arm;
                const auto & sample = state.samples[arm];
                if (sample.count && (best < 0 || sample.rate() > state.samples[best].rate())) best = arm;
                // Probe width first. Probe optional work at bounded intervals, then
                // revisit stale alternatives as the output moves from prose to code.
                const int64_t age = ordinal - sample.last;
                const int64_t priority = !sample.count ? 1000 - arm : sample.count < 2 ? 250 - arm : age;
                if ((sample.count < 2 || age >= 48) && priority > best_probe_priority) {
                    best_probe_priority = priority;
                    probe = arm;
                }
            }
        }
        if (economy < 0) return choice;
        const int last = state.last_arm;
        if (best >= 0 && last >= 0 && active[last] && state.samples[last].rate() >= state.samples[best].rate() * 0.96) {
            best = last;
        }
        // Cold baselines get two observations before probing an expensive path.
        int chosen = best >= 0 ? best : economy;
        if (state.samples[economy].count < 2) {
            chosen = economy;
        } else if (probe >= 0 && ((probe / 2 == economy / 2 && ordinal <= 5) || ordinal % 8 == 0)) {
            chosen = probe;
        }
        state.last_arm = chosen;

        const unsigned features = profiles[chosen / 2] & available;
        bool acquire_recycle = (features & proposal_recycle) != 0;
        if (adapt_features && (available & proposal_recycle) && !acquire_recycle && ordinal % 8 == 7) {
            // Recycle entries come from verified logits. Seed an imminent probe
            // with fresh alternatives instead of measuring an empty cache.
            acquire_recycle = probe >= 0 && (profiles[probe / 2] & proposal_recycle) != 0;
        }
        return {chosen % 2 ? 15 : 7, features, region, chosen, acquire_recycle};
    }

    void observe(const draft_choice & choice, int64_t elapsed_us, int committed) {
        if (choice.region < 0 || choice.region >= int(cells.size()) || choice.arm < 0 || choice.arm >= actions ||
                committed < 1 || committed > choice.depth + 1) return;
        auto & state = cells[choice.region];
        state.samples[choice.arm].observe(committed, elapsed_us, state.ordinal);
    }

    double reference_rate(const draft_choice & choice) const {
        if (choice.region < 0 || choice.region >= int(cells.size()) || choice.arm < 0 || choice.arm >= actions) return 0.;
        return cells[choice.region].samples[choice.arm].rate();
    }
};

// The normal profile also tries the stateless n-gram proposer. Its
// accept(other=true) is a no-op. Other multi-drafter stacks stay unchanged.
inline bool copy_compatible(const std::vector<common_speculative_type> & types) {
    constexpr auto draft = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    constexpr auto simple = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    if (types.size() == 1) return types.front() == draft;
    return types.size() == 2 &&
        ((types.front() == simple && types.back() == draft) ||
         (types.front() == draft && types.back() == simple));
}

struct copy_span {
    std::size_t first = 0;
    int count = 0;
};

inline copy_span find_copy(const int32_t * history, std::size_t size, int32_t anchor, int cap) {
    constexpr int minimum_match = 8;
    constexpr int max_match = 48;
    constexpr std::size_t window = 65536;
    if (!history || anchor < 0 || cap < 7 || size < 2 * minimum_match + 7) return {};
    cap = std::min(cap, 15);
    const std::size_t query_start = size - (minimum_match - 1);
    const std::size_t first = size > window ? size - window : 0;
    int longest = 0;
    copy_span best;
    unsigned matches = 0;
    for (std::size_t next = query_start - 7; next > first + minimum_match - 1; --next) {
        if (history[next - 1] != anchor) continue;
        int match = 1;
        while (match < max_match && std::size_t(match) < next - first &&
                history[next - 1 - match] == history[size - match]) {
            ++match;
        }
        if (match < minimum_match || match < longest) continue;
        const int available = int(std::min<std::size_t>(cap, query_start - next));
        if (match > longest) {
            longest = match;
            best = {next, available};
        } else {
            // Equally strong matches must agree on every copied candidate.
            int shared = 0;
            while (shared < std::min(available, best.count) && history[next + shared] == history[best.first + shared]) {
                ++shared;
            }
            best.count = shared;
        }
        if (++matches == 64) break;
    }
    const int depth = best.count >= 15 && longest >= 14 ? 15 : best.count >= 7 ? 7 : 0;
    return {best.first, depth};
}

class copy_policy {
    int cooldown = 0;
    int failures = 0;
public:
    bool ready() {
        if (!cooldown) return true;
        --cooldown;
        return false;
    }

    void observe(int committed, int depth, int64_t elapsed_us, double reference_rate) {
        if (depth < 7 || committed < 1 || elapsed_us < 1) return;
        if (committed * 2 <= depth || (reference_rate > 0. && committed / double(elapsed_us) < reference_rate * 0.88)) {
            if (++failures >= 2) {
                cooldown = 16;
                failures = 0;
            }
        } else {
            failures = 0;
        }
    }
};

} // namespace muse38kn
