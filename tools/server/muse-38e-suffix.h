#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace muse38e {

class suffix {
    static constexpr std::array<std::size_t, 7> lengths{3, 5, 8, 13, 21, 34, 55};
    static constexpr std::size_t ways = 4;
    static constexpr std::size_t max_history = std::size_t{1} << 21;
    static constexpr uint32_t position_mask = (uint32_t{1} << 22) - 1;
    static constexpr std::size_t min_buckets = 1024;
    static constexpr std::size_t max_buckets = std::size_t{1} << 21;
    static constexpr uint64_t base = 11400714819323198485ULL;

    using bucket = std::array<uint32_t, ways>;
    std::vector<bucket> index;
    std::vector<int32_t> history;
    std::vector<uint64_t> prefix;
    std::array<uint64_t, lengths.back() + 1> powers{};

    static uint64_t token_value(int32_t token) {
        return uint64_t{static_cast<uint32_t>(token)} + 1;
    }

    static std::size_t bucket_count(std::size_t count) {
        std::size_t capacity = min_buckets;
        while (capacity < count * 2 && capacity < max_buckets) {
            capacity *= 2;
        }
        return capacity;
    }

    std::size_t key(uint64_t hash, std::size_t length_index) const {
        hash ^= (length_index + 1) * 0xd6e8feb86659fd93ULL;
        hash ^= hash >> 32;
        hash *= 0xd6e8feb86659fd93ULL;
        return (hash ^ (hash >> 32)) & (index.size() - 1);
    }

    uint64_t suffix_hash(std::size_t end, std::size_t length) const {
        return prefix[end] - prefix[end - length] * powers[length];
    }

    void record(std::size_t end) {
        for (std::size_t k = 0; k < lengths.size() && lengths[k] <= end; ++k) {
            bucket & b = index[key(suffix_hash(end, lengths[k]), k)];
            // Save the position of the known token following this suffix.
            std::move_backward(b.begin(), b.end() - 1, b.end());
            b.front() = (static_cast<uint32_t>(k) << 22) | static_cast<uint32_t>(end);
        }
    }

    bool matches(std::size_t end, std::size_t length, const int32_t * extra, std::size_t n_extra) const {
        const std::size_t from_extra = std::min(n_extra, length);
        const std::size_t from_history = length - from_extra;
        for (std::size_t i = 0; i < from_extra; ++i) {
            if (history[end - 1 - i] != extra[n_extra - 1 - i]) {
                return false;
            }
        }
        for (std::size_t i = 0; i < from_history; ++i) {
            if (history[end - from_extra - 1 - i] != history[history.size() - 1 - i]) {
                return false;
            }
        }
        return true;
    }

public:
    // History is request-local. The caller supplies a prompt and appends only committed tokens.
    void reset(const int32_t * ids, std::size_t len) {
        if (len > max_history) {
            ids += len - max_history;
            len = max_history;
        }
        index.assign(bucket_count(len), {});
        powers[0] = 1;
        for (std::size_t i = 1; i < powers.size(); ++i) {
            powers[i] = powers[i - 1] * base;
        }
        if (len) {
            history.assign(ids, ids + len);
        } else {
            history.clear();
        }
        prefix.resize(len + 1);
        prefix[0] = 0;
        for (std::size_t i = 0; i < len; ++i) {
            record(i);
            prefix[i + 1] = prefix[i] * base + token_value(ids[i]);
        }
    }

    void append(int32_t token) {
        if (index.empty()) {
            reset(nullptr, 0);
        }
        if (history.size() == max_history) {
            // Keep the newest section if used beyond the supported model context.
            std::vector<int32_t> tail(history.begin() + max_history / 4, history.end());
            reset(tail.data(), tail.size());
        }
        const std::size_t end = history.size();
        if (end >= index.size() && index.size() < max_buckets) {
            index.assign(bucket_count(end), {});
            for (std::size_t i = 0; i < end; ++i) {
                record(i);
            }
        }
        record(end);
        history.push_back(token);
        prefix.push_back(prefix.back() * base + token_value(token));
    }

    // Extra is the proposed path after the current anchor. Return distinct continuations with evidence in [0, 1].
    int candidates(const int32_t * extra, std::size_t n_extra, int32_t * ids, double * strength, int limit) const {
        if (limit <= 0 || index.empty()) {
            return 0;
        }
        struct candidate {
            int32_t token;
            double votes;
            std::size_t longest;
            std::size_t latest;
        };
        std::array<candidate, lengths.size() * ways> options;
        std::array<std::size_t, lengths.size() * ways> seen;
        std::size_t count = 0, seen_count = 0;
        double total = 0.0;
        std::array<uint64_t, lengths.back() + 1> extra_suffix{};
        const std::size_t extra_count = std::min(n_extra, extra_suffix.size() - 1);
        for (std::size_t i = 1; i <= extra_count; ++i) {
            extra_suffix[i] = extra_suffix[i - 1] + token_value(extra[n_extra - i]) * powers[i - 1];
        }
        for (std::size_t k = lengths.size(); k-- > 0;) {
            const std::size_t length = lengths[k];
            const std::size_t used = std::min(extra_count, length);
            const std::size_t from_history = length - used;
            if (from_history > history.size()) {
                continue;
            }
            const uint64_t hash = suffix_hash(history.size(), from_history) * powers[used] + extra_suffix[used];
            for (const uint32_t entry : index[key(hash, k)]) {
                if (entry == 0 || (entry >> 22) != k) {
                    continue;
                }
                const std::size_t end = entry & position_mask;
                if (std::find(seen.begin(), seen.begin() + seen_count, end) != seen.begin() + seen_count ||
                        !matches(end, length, extra, n_extra)) {
                    continue;
                }
                seen[seen_count++] = end;
                const int32_t tok = history[end];
                // Longer matches outweigh shorter ones in case of conflicting continuations.
                const double vote = static_cast<double>(length * length);
                total += vote;
                auto it = std::find_if(options.begin(), options.begin() + count,
                        [tok](const candidate & cand) { return cand.token == tok; });
                if (it == options.begin() + count) {
                    options[count++] = {tok, vote, length, end};
                } else {
                    it->votes += vote;
                    it->latest = std::max(it->latest, end);
                }
            }
        }
        auto end = options.begin() + std::min<std::size_t>(count, limit);
        std::partial_sort(options.begin(), end, options.begin() + count, [](const candidate & a, const candidate & b) {
            if (a.votes != b.votes) {
                return a.votes > b.votes;
            }
            return a.latest == b.latest ? a.token < b.token : a.latest > b.latest;
        });
        int n = 0;
        for (auto it = options.begin(); it != end; ++it, ++n) {
            ids[n] = it->token;
            const double reliability = static_cast<double>(it->longest) / (it->longest + 6.0);
            strength[n] = reliability * it->votes / total;
        }
        return n;
    }
};

} // namespace muse38e

