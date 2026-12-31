#pragma once

#include <algorithm>
#include <cmath>

namespace muse38l {

class balance {
public:
    static constexpr int alignment = 256;

    // One instance belongs to a serialized CUDA context. Return zero when the shard is ineligible.
    int choose(int total, int batch, int percent, int max_secondary) {
        auto * sample = bucket(total, batch);
        if (!sample || percent < 15 || percent > 50 || max_secondary < alignment) {
            return 0;
        }
        const int capacity = std::min(total - alignment, align_down(max_secondary));
        const int nearest = aligned_ratio(total, percent);
        const int start = std::min(nearest, capacity);
        const int upper = std::min(capacity, aligned_ratio(total, std::min(percent + 6, 50)));
        const int lower = std::min(start, aligned_ratio(total, std::max(percent - 6, 15)));
        if (sample->secondary == 0 || sample->nominal != start ||
            sample->lower != lower || sample->upper != upper) {
            *sample = {start, lower, upper, start};
        }
        return sample->secondary;
    }

    // Timings are complete elapsed milliseconds for each branch, measured on its own device.
    void observe(int total, int batch, int secondary, float local_ms, float remote_ms) {
        auto * sample = bucket(total, batch);
        if (!sample || secondary == 0 || secondary != sample->secondary ||
            !std::isfinite(local_ms) || !std::isfinite(remote_ms) || local_ms <= 0 || remote_ms <= 0) {
            return;
        }
        // Both branch measurements must include a useful amount of work.
        if (std::max(local_ms, remote_ms) < 0.01f) {
            return;
        }

        const double left = local_ms;
        const double right = remote_ms;
        const double local_per_channel = left / (total - secondary);
        const double remote_per_channel = right / secondary;
        const double ideal = total * local_per_channel / (local_per_channel + remote_per_channel);
        const double measured = std::clamp(ideal, double(sample->lower), double(sample->upper));
        if (sample->count == 0) {
            sample->estimate = measured;
        } else {
            sample->estimate += (measured - sample->estimate) * 0.20;
        }

        // Allow a single block per observation window. A margin suppresses reversals near a tie.
        if (++sample->count < 16) {
            return;
        }
        constexpr double margin = alignment * 0.60;
        int shift = 0;
        if (sample->estimate > secondary + margin) {
            shift = alignment;
        } else if (sample->estimate < secondary - margin) {
            shift = -alignment;
        }
        sample->secondary = std::clamp(secondary + shift, sample->lower, sample->upper);
        sample->count = 0;
    }

private:
    struct state {
        int nominal = 0;
        int lower = 0;
        int upper = 0;
        int secondary = 0;
        int count = 0;
        double estimate = 0;
    };

    // Separate single-token and verification shapes. Group larger prompt batches by width.
    state entries[3][21] = {};

    static constexpr int align_down(int value) {
        return value / alignment * alignment;
    }

    static constexpr int aligned_ratio(int total, int percent) {
        const int divisor = 100 * alignment;
        return std::clamp((total * percent + divisor / 2) / divisor * alignment,
                          alignment, total - alignment);
    }

    state * bucket(int total, int batch) {
        if (batch < 1 || batch > 512) {
            return nullptr;
        }
        int shape;
        switch (total) {
            case 19968: shape = 0; break;
            case  4096: shape = 1; break;
            case  6656: shape = 2; break;
            default: return nullptr;
        }
        int index = batch - 1;
        if (batch > 16) {
            index = 16;
            for (int cutoff = 32; batch > cutoff; cutoff *= 2) {
                ++index;
            }
        }
        return &entries[shape][index];
    }
};

} // namespace muse38l
