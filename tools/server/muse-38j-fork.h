#pragma once

#include "muse-38j-fork-score.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace muse38j {

class fork_history {
    std::array<std::int32_t, fork_window_size> tokens{};
    std::int64_t next_position = -1;
    int start = 0;
    int count = 0;

    static bool flag(const char * name) {
        const char * value = std::getenv(name);
        return value && value[0] == '1' && value[1] == '\0';
    }

    static float pmi(int joint, int context, int marginal, int total) {
        if (joint < 2 || marginal <= 0 || total <= 0) {
            return 0.0f;
        }
        // Shrink the conditional estimate toward the observed unigram rate.
        constexpr double prior_count = 2.0;
        const double baseline = double(marginal) / total;
        const double conditional = (joint + prior_count * baseline) / (context + prior_count);
        const double lift = std::log(conditional / baseline);
        return float(std::clamp(lift, 0.0, double(fork_max_evidence)));
    }

    static bool validate(const fork_profile & profile, const std::int32_t * verified, int count) {
        if (profile.size <= 0 || profile.size > fork_profile_capacity ||
                profile.anchor != verified[count - 1] ||
                profile.prefix_size != std::min(count - 1, fork_max_context - 1)) {
            return false;
        }
        for (int i = 0; i < profile.prefix_size; ++i) {
            if (profile.prefix[i] != verified[count - 1 - profile.prefix_size + i]) {
                return false;
            }
        }
        for (int i = 0; i < profile.size; ++i) {
            const auto & entry = profile.entries[i];
            const auto & key = entry.key;
            if (key.length < 1 || key.length > fork_max_context ||
                    !(entry.evidence > 0.0f) || entry.evidence > fork_max_evidence ||
                    (i > 0 && !fork_key_less(profile.entries[i - 1].key, key))) {
                return false;
            }
            int joint = 0;
            int context = 0;
            int marginal = 0;
            for (int j = key.length; j < count; ++j) {
                const bool matches_context = std::equal(
                        key.context, key.context + key.length, verified + j - key.length);
                const bool matches_candidate = verified[j] == key.candidate;
                joint += matches_context && matches_candidate;
                context += matches_context;
                marginal += matches_candidate;
            }
            if (entry.evidence != pmi(joint, context, marginal, count - key.length)) {
                return false;
            }
        }
        return true;
    }

public:
    static bool enabled() {
        static const bool value = flag("MUSE_38J") && flag("MUSE_38J_FORK");
        return value;
    }

    void reset() {
        start = 0;
        count = 0;
        next_position = -1;
    }

    void update(std::int64_t position, std::int32_t token) {
        if (!enabled()) {
            return;
        }
        if (position < 0 || position == std::numeric_limits<std::int64_t>::max() || token < 0) {
            reset();
            return;
        }
        if (position != next_position) {
            reset();
        }
        if (count == fork_window_size) {
            tokens[start] = token;
            start = (start + 1) % fork_window_size;
        } else {
            tokens[(start + count) % fork_window_size] = token;
            ++count;
        }
        next_position = position + 1;
    }

    bool prepare(std::int64_t position, std::int32_t anchor, fork_profile & output) const {
        output.size = 0;
        if (!enabled() || count < 4 || position != next_position ||
                anchor < 0 || anchor != tokens[(start + count - 1) % fork_window_size]) {
            return false;
        }

        std::array<std::int32_t, fork_window_size> verified;
        for (int i = 0; i < count; ++i) {
            verified[i] = tokens[(start + i) % fork_window_size];
        }
        output.anchor = anchor;
        output.prefix_size = std::min(count - 1, fork_max_context - 1);
        for (int i = 0; i < output.prefix_size; ++i) {
            output.prefix[i] = verified[count - 1 - output.prefix_size + i];
        }

        std::array<fork_key, fork_window_size> windows;
        std::array<std::int32_t, fork_window_size> marginal;
        for (int length = 1; length <= fork_max_context; ++length) {
            const int total = count - length;
            for (int i = 0; i < total; ++i) {
                auto & key = windows[i];
                key = {length, {}, verified[i + length]};
                std::copy_n(verified.data() + i, length, key.context);
                marginal[i] = key.candidate;
            }
            std::sort(windows.begin(), windows.begin() + total, fork_key_less);
            std::sort(marginal.begin(), marginal.begin() + total);
            int context_end = 0;
            for (int context_start = 0; context_start < total; context_start = context_end) {
                const auto & context = windows[context_start];
                context_end = context_start + 1;
                while (context_end < total &&
                        fork_same_context(context, windows[context_end])) {
                    ++context_end;
                }
                int joint_end = context_start;
                for (int joint_start = context_start; joint_start < context_end; joint_start = joint_end) {
                    const auto & key = windows[joint_start];
                    joint_end = joint_start + 1;
                    while (joint_end < context_end && windows[joint_end].candidate == key.candidate) {
                        ++joint_end;
                    }
                    const int joint = joint_end - joint_start;
                    if (joint < 2) {
                        continue;
                    }
                    const auto frequency = std::equal_range(
                            marginal.begin(), marginal.begin() + total, key.candidate);
                    const float evidence = pmi(joint, context_end - context_start,
                            int(frequency.second - frequency.first), total);
                    if (evidence > 0.0f) {
                        if (output.size >= fork_profile_capacity) {
                            output.size = 0;
                            return false;
                        }
                        output.entries[output.size++] = {key, evidence};
                    }
                }
            }
        }

        if (output.size == 0) {
            return false;
        }
        static const bool check = flag("MUSE_38J_VALIDATE");
        if (check && !validate(output, verified.data(), count)) {
            output.size = 0;
            static const bool reported = [] {
                std::fputs("Muse 38j fork history validation failed\n", stderr);
                return true;
            }();
            (void) reported;
            return false;
        }
        return true;
    }
};

} // namespace muse38j
