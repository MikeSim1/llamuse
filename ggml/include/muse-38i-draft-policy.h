#pragma once

#include <array>
#include <algorithm>
#include <cstdint>

namespace muse38i::draft {

constexpr int min_context = 65536;
constexpr int question_window = 128;
constexpr int max_generated = 1024;
constexpr float old_history_bias = -1.f;

// The target has a full-attention question pass of 128 tokens. Limit
// the emphasis to that region, or the final user message if it begins
// within it. Raw completions and restored slots use the same boundary.
inline int question_start(int prompt_end, int last_user_start) {
    if (prompt_end <= min_context) return -1;
    const int earliest = prompt_end - question_window;
    return last_user_start >= earliest && last_user_start < prompt_end
            ? last_user_start : earliest;
}

inline bool eligible(int anchor, int prompt_end, int start) {
    return prompt_end > min_context && start >= prompt_end - question_window &&
            start < prompt_end && anchor >= prompt_end &&
            int64_t(anchor) - prompt_end < max_generated;
}

inline float bias(int position, int start) {
    return start >= 0 && position < start ? old_history_bias : 0.f;
}

struct band {
    // Counterbalance the order of each pair so rising or falling task
    // difficulty does not consistently favor one of the two arms.
    static constexpr int pairs = 8;
    static constexpr int hold_rounds = 32;

    int progress = 0;
    int hold = 0;
    bool prefer_bias = false;
    int baseline_sum = 0;
    int biased_sum = 0;

    bool choose() const {
        return hold ? prefer_bias : ((progress ^ (progress >> 1)) & 1) != 0;
    }

    void observe(bool selected_bias, int n_accepted) {
        if (hold) {
            --hold;
            return;
        }
        if (selected_bias) biased_sum += n_accepted;
        else baseline_sum += n_accepted;
        if (++progress == pairs * 2) {
            // At least one extra token every four rounds. Use the native
            // attention prior when the results are close or tied.
            prefer_bias = biased_sum >= baseline_sum + pairs / 4;
            progress = baseline_sum = biased_sum = 0;
            hold = hold_rounds;
        }
    }
};

struct policy {
    std::array<band,15> widths;
    int pending_width = 0;
    bool pending_bias = false;
    int biased_rounds = 0;
    int native_rounds = 0;
    int biased_accepted = 0;
    int native_accepted = 0;

    bool begin(int width) {
        pending_width = width > 0 && width <= int(widths.size()) ? width : 0;
        pending_bias = pending_width && widths[pending_width - 1].choose();
        return pending_bias;
    }

    void discard() {
        pending_width = 0;
    }

    bool accept(int n_accepted) {
        if (!pending_width || n_accepted < 0 || n_accepted > pending_width) {
            discard();
            return false;
        }
        widths[pending_width - 1].observe(pending_bias, n_accepted);
        if (pending_bias) {
            ++biased_rounds;
            biased_accepted += n_accepted;
        } else {
            ++native_rounds;
            native_accepted += n_accepted;
        }
        discard();
        return true;
    }
};

} // namespace muse38i::draft
