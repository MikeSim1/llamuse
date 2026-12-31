#ifndef MUSE_ADAPTIVE_H
#define MUSE_ADAPTIVE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace muse_adaptive {

// One policy belongs to one active sequence. Only committed tokens are added.
// A caller can discard this policy and fall back to the existing tree at any time.
class policy {
public:
    static constexpr int short_width = 8;
    static constexpr int long_width = 16;

    void reset() {
        history_.clear();
        token_count_ = 0;
        suffix_count_ = 0;
        tracks_ = {};
    }

    void seed(const std::int32_t *tokens, std::size_t count) {
        reset();
        if (!tokens) {
            return;
        }
        const std::size_t retained = std::min(count, seed_limit);
        for (std::size_t i = count - retained; i < count; ++i) {
            append(tokens[i]);
        }
    }

    void append(std::int32_t token) {
        if (token < 0) {
            // A special non-token boundary cannot join two contexts.
            suffix_count_ = 0;
            return;
        }
        if (token_count_ == std::numeric_limits<std::uint64_t>::max()) {
            reset();
        }
        ++token_count_;
        if (history_.empty()) {
            history_.resize(bucket_count * (max_prefix - min_prefix + 1));
        }
        for (std::size_t n = min_prefix; n <= suffix_count_; ++n) {
            const auto *prefix = suffix_.data() + suffix_count_ - n;
            auto & item = history_[bucket(prefix, n)];
            if (!matches(item, prefix, n) || token_count_ - item.last_seen > history_limit) {
                item = {};
                item.length = n;
                std::copy_n(prefix, n, item.prefix.begin());
                item.token = token;
                item.streak = 1;
            } else if (item.token != token) {
                item.token = token;
                item.streak = 1;
                item.contested = true;
            } else if (item.streak < confidence_limit) {
                ++item.streak;
            }
            item.last_seen = token_count_;
        }
        if (suffix_count_ == max_prefix) {
            std::move(suffix_.begin() + 1, suffix_.end(), suffix_.begin());
            --suffix_count_;
        }
        suffix_[suffix_count_++] = token;
    }

    void observe(int verified_width, const std::int32_t *tokens, std::size_t count,
                 double millis, bool sampled) {
        if (!tokens || count == 0) {
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            append(tokens[i]);
        }
        // Committed tokens can still be synchronized with append or with a
        // non-finite time when the caller interrupted measurement.
        if ((verified_width != short_width && verified_width != long_width) ||
            count > static_cast<std::size_t>(verified_width) ||
            !std::isfinite(millis) || millis <= 0) {
            return;
        }
        auto & track = tracks_[sampled ? 1 : 0];
        auto & stat = verified_width == short_width ? track.narrow : track.wide;
        stat.add(millis, static_cast<double>(count));
        if (track.rounds < std::numeric_limits<std::uint32_t>::max()) {
            ++track.rounds;
        }
        if (verified_width == long_width) {
            track.short_since_wide = 0;
        } else if (track.short_since_wide < probe_interval) {
            ++track.short_since_wide;
        }
    }

    // A caller must pass the width the current lattice actually exposes.
    // allow16 means the caller has a compatible 16-position verification path.
    // For other widths the caller's original fallback remains in control.
    int width(int available_width, bool allow16, bool sampled) const {
        if (available_width != long_width) {
            return available_width;
        }
        const auto & track = tracks_[sampled ? 1 : 0];
        if (!allow16 || track.narrow.observations < warmup_rounds ||
            track.narrow.kept < (sampled ? 2.4 : 3.4)) {
            return short_width;
        }
        if (track.wide.observations < initial_probes) {
            // Pace initial probes to avoid using a block of consecutive slow rounds.
            return track.short_since_wide >= initial_probe_spacing ? long_width : short_width;
        }
        const bool wide_wins = track.wide.ms_per_token() < track.narrow.ms_per_token() * 0.96;
        if (wide_wins) {
            // Keep a live narrow baseline and allow both modes to adapt.
            return (track.rounds % narrow_sample_interval == 0) ? short_width : long_width;
        }
        return track.short_since_wide >= probe_interval ? long_width : short_width;
    }

    int leaf_limit(int verified_width, bool sampled) const {
        const auto & track = tracks_[sampled ? 1 : 0];
        if (verified_width != short_width && verified_width != long_width) {
            return verified_width / 2;
        }
        const auto & current = verified_width == short_width ? track.narrow : track.wide;
        // Favor depth when the drafter is already producing longer matches.
        // Before measurement, retain the existing half-width leaf limit.
        if (current.observations >= warmup_rounds &&
            current.kept >= verified_width * (sampled ? 0.46 : 0.59)) {
            return verified_width / 2 - 1;
        }
        return verified_width / 2;
    }

    // A positive, bounded prior for an existing lattice edge. The caller must
    // continue to verify the target distribution independently of this score.
    double prior(const std::int32_t *path, std::size_t count, std::int32_t candidate) const {
        const auto predicted = continuation(path, count);
        return predicted.token == candidate ? predicted.multiplier : 1.0;
    }

    // Evaluate the history lookup once per expanded node instead of once per
    // candidate. This variant reports a single edge boost to the caller.
    struct hint {
        std::int32_t token = -1;
        double multiplier = 1.0;
    };

    hint continuation(const std::int32_t *path, std::size_t count) const {
        if (history_.empty() || (count && !path)) {
            return {};
        }
        std::array<std::int32_t, max_prefix> prefix{};
        const auto path_length = std::min(count, max_prefix);
        const auto history_length = std::min(max_prefix - path_length, suffix_count_);
        std::copy_n(suffix_.data() + suffix_count_ - history_length, history_length, prefix.begin());
        if (path_length) {
            std::copy_n(path + count - path_length, path_length, prefix.begin() + history_length);
        }
        const auto length = path_length + history_length;
        for (std::size_t n = length; n >= min_prefix; --n) {
            const auto * tail = prefix.data() + length - n;
            const auto & item = history_[bucket(tail, n)];
            if (!matches(item, tail, n) || token_count_ - item.last_seen > history_limit) {
                continue;
            }
            // A conflicting recent continuation needs repeated confirmation.
            if (item.contested && item.streak < 3) {
                return {};
            }
            const double boost = 1.0 + 0.035 * static_cast<double>(n - min_prefix + 1)
                                     + 0.02 * static_cast<double>(item.streak);
            return {item.token, std::min(boost, 1.22)};
        }
        return {};
    }

private:
    static constexpr std::size_t min_prefix = 3;
    static constexpr std::size_t max_prefix = 6;
    static constexpr std::size_t bucket_count = 1024;
    static constexpr std::size_t seed_limit = 2048;
    static constexpr std::uint64_t history_limit = seed_limit;
    static constexpr unsigned confidence_limit = 8;
    static constexpr unsigned warmup_rounds = 12;
    static constexpr unsigned initial_probes = 4;
    static constexpr unsigned initial_probe_spacing = 4;
    static constexpr unsigned probe_interval = 48;
    static constexpr unsigned narrow_sample_interval = 8;

    struct entry {
        std::array<std::int32_t, max_prefix> prefix{};
        std::uint64_t last_seen = 0;
        std::size_t length = 0;
        std::int32_t token = -1;
        unsigned streak = 0;
        bool contested = false;
    };

    struct rate {
        double millis = 0;
        double kept = 0;
        unsigned observations = 0;

        void add(double next_millis, double next_kept) {
            if (observations == 0) {
                millis = next_millis;
                kept = next_kept;
            } else {
                constexpr double alpha = 0.16;
                millis += alpha * (next_millis - millis);
                kept += alpha * (next_kept - kept);
            }
            if (observations < std::numeric_limits<unsigned>::max()) {
                ++observations;
            }
        }

        double ms_per_token() const { return millis / kept; }
    };

    struct mode {
        rate narrow;
        rate wide;
        std::uint32_t rounds = 0;
        unsigned short_since_wide = 0;
    };

    std::vector<entry> history_;
    std::array<std::int32_t, max_prefix> suffix_{};
    std::array<mode, 2> tracks_{};
    std::uint64_t token_count_ = 0;
    std::size_t suffix_count_ = 0;

    static std::size_t bucket(const std::int32_t *prefix, std::size_t length) {
        std::uint64_t value = 0xcbf29ce484222325ULL;
        for (std::size_t i = 0; i < length; ++i) {
            value ^= static_cast<std::uint32_t>(prefix[i]);
            value *= 0x100000001b3ULL;
        }
        value ^= value >> 32;
        return (length - min_prefix) * bucket_count + (value & (bucket_count - 1));
    }

    static bool matches(const entry &item, const std::int32_t *prefix, std::size_t length) {
        return item.length == length && std::equal(prefix, prefix + length, item.prefix.begin());
    }
};

} // namespace muse_adaptive

#endif
