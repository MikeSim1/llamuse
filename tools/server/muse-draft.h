#pragma once

#include "muse-38g-budget.h"

#include <algorithm>
#include <cstdint>

namespace muse_draft {

struct policy {
    verifier_budget verification;
    static constexpr int short_depth = 3;
    static constexpr int probe_rounds = 8;
    static constexpr int short_rounds = 32;
    static constexpr int retry_rounds = 64;

    // The trained DFlash2 block supports 15 proposals. Probe that width
    // only after repeated high acceptance at 7. During a probe we count
    // useful tokens beyond the normal depth and measure its cost per row.
    int wide_observed = 0;
    int wide_commits = 0;
    int wide_extra = 0;
    int64_t wide_us = 0;
    int normal_commits = 0;
    int64_t normal_us = 0;
    int retry_wide = 0;
    bool use_wide = false;

    int observed = 0;
    int commits_at_short_depth = 0;
    int additional_commits = 0;
    int cooldown = 0;
    int retry = 0;
    int full_commits = 0;
    int64_t full_us = 0;
    int short_observed = 0;
    int short_commits = 0;
    int64_t short_us = 0;

    int depth(int n_max, int n_min, int remaining) const {
        if (n_max == 15 && n_min <= 7) {
            if (use_wide && remaining >= 15) return 15;
            n_max = 7;
        }
        const int limit = std::min(n_max, remaining);
        if (limit <= short_depth || n_min > short_depth) {
            return 0;
        }
        return cooldown ? short_depth : limit;
    }

    void observe(int requested, int proposed, int accepted, int n_max, int64_t elapsed_us,
                 bool allow_short_probe = true) {
        if (n_max == 15 && requested == 15 && proposed == 15) {
            wide_commits += 1 + accepted;
            wide_extra += std::max(0, accepted - 7);
            wide_us += elapsed_us;
            if (++wide_observed == 16) {
                // Use measured time per committed token and wins
                // beyond seven proposals as a second signal. Hold off
                // after too few useful continuations or high measured cost.
                if (wide_commits < 72 || wide_extra < 8 ||
                        (normal_us > 0 && double(wide_us)*normal_commits >
                         1.12*double(normal_us)*wide_commits)) {
                    use_wide = false;
                    retry_wide = 24;
                }
                wide_commits = wide_extra = wide_observed = 0;
                wide_us = 0;
            }
            return;
        }
        const bool allow_wide = n_max == 15;
        if (allow_wide) n_max = 7;
        if (requested == short_depth && n_max > short_depth) {
            if (cooldown > 0) {
                --cooldown;
                if (short_observed < probe_rounds) {
                    ++short_observed;
                    short_commits += 1 + accepted;
                    short_us += elapsed_us;

                    // Test the shorter setting directly because kernel and graph
                    // dispatch can make it slower even when it tests fewer tokens.
                    if (short_observed == probe_rounds && full_us > 0 &&
                            double(short_us) * full_commits >= 0.99 * double(full_us) * short_commits) {
                        cooldown = 0;
                        retry = retry_rounds;
                    }
                }
                if (!cooldown) {
                    full_commits = 0;
                    full_us = 0;
                }
            }
            return;
        }
        if (requested != n_max || proposed <= short_depth) {
            return;
        }

        if (allow_wide && retry_wide) --retry_wide;
        // Suppress further short probes during cooldown. Continue
        // measuring so a change to predictable text can widen immediately.
        const bool skip_short = retry > 0;
        if (skip_short) --retry;

        // Tallies estimate how many committed tokens a longer verification
        // adds to the rounds that could also have run at short depth.
        commits_at_short_depth += 1 + std::min(accepted, short_depth);
        additional_commits += std::max(0, accepted - short_depth);
        full_commits += 1 + accepted;
        full_us += elapsed_us;
        if (++observed == probe_rounds) {
            // On the resident sampled path, an easy lead-in can hide a much less
            // predictable continuation. Require six commits per round before a
            // sixteen-row probe. Keep the calibrated long-context policy intact.
            const int wide_threshold = allow_short_probe ? 38 : 6 * probe_rounds;
            if (allow_wide && retry_wide == 0 && full_commits >= wide_threshold && additional_commits >= 10) {
                use_wide = true;
                normal_us = full_us;
                normal_commits = full_commits;
            }
            // The short probe loses the 8-row tree. Restrict it to
            // stretches averaging at most two committed tokens per round.
            if (allow_short_probe && !skip_short && full_commits <= 2 * probe_rounds &&
                    10 * additional_commits < commits_at_short_depth) {
                cooldown = short_rounds;
                short_observed = 0;
                short_commits = 0;
                short_us = 0;
            } else {
                full_commits = 0;
                full_us = 0;
            }
            observed = 0;
            commits_at_short_depth = 0;
            additional_commits = 0;
        }
    }
};

} // namespace muse_draft
