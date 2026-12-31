#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

// A tokenizer-independent trigger for a single full-history decode step.
// Offsets always refer to immutable prompt rows. No draft IDs, model output
// scores, CUDA state, vocabulary strings or cache-format changes are needed.
namespace dense_refresh {

struct decision {
    int boundary = -1;
    int length = 0;
    int ahead = 0;
    explicit operator bool() const { return boundary >= 0; }
};

class policy {
    using token = int32_t;
    static constexpr int query = 64, min_key = 3, max_key = 8, rare = 8, span = 6;
    static constexpr int cooldown = 24, budget_window = 128;
    struct occurrences {
        int count = 0;
        int positions[rare] = {};
        void add(int i) {
            if (count < rare) positions[count] = i;
            if (count <= rare) ++count;
        }
    };
    struct alternatives {
        int count = 0, distinct = 0;
        token values[4] = {};
        void add(token t) {
            if (count < 8) ++count;
            if (distinct < 4 && std::find(values, values + distinct, t) == values + distinct) {
                values[distinct++] = t;
            }
        }
        bool ambiguous() const { return count >= 8 && distinct == 4; }
    };
    struct rule {
        token last;
        int end, length, ahead;
    };
    uint64_t request = 0;
    int prompt = 0;
    int last_generated = 0;
    int previous = -budget_window, latest = -budget_window;
    std::vector<rule> rules;
    std::vector<int> used;
    std::vector<int32_t> offsets;

    static uint64_t cue(token a, token b) {
        return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
    }

    // Two linear passes once per request. All working tables are bounded by
    // query length and the occurrence cap, regardless of document length.
    void build(const token * doc, int size, int tail) {
        const int n = size - tail;
        const token * q = doc + size - query;
        std::array<std::array<occurrences, max_key>, query> hits{};
        std::array<int, 1024> head{};
        std::array<int, query> link{};
        const auto bucket = [](token t) { return uint32_t(t) % 1024; };
        for (int j = query-1; j >= 0; --j) {
            auto & h = head[bucket(q[j])];
            const int len = std::min(j+1, max_key);
            bool duplicate = false;
            for (int v = h; v && !duplicate; v = link[v-1]) {
                duplicate = std::equal(q+j+1-len, q+j+1, q+v-len);
            }
            if (duplicate) continue;
            link[j] = h;
            h = j + 1;
        }
        for (int i = 0; i < n; ++i) {
            auto * edge = &head[bucket(doc[i])];
            while (*edge) {
                const int j = *edge - 1;
                const int len = std::min(j+1, max_key);
                for (int w = 0; w < len && w <= i && q[j-w] == doc[i-w]; ++w) {
                    hits[j][w].add(i);
                }
                // If the longest phrase is frequent every suffix is too.
                if (hits[j][len-1].count > rare) *edge = link[j];
                else edge = &link[j];
            }
        }

        // Extend a short, ambiguous key just enough to separate distinct
        // records, including tokenizers that split identifiers character by
        // character. Never extend a key that already identifies one location.
        struct key { int end, width, count; };
        std::vector<key> keys;
        for (const auto & row : hits) {
            for (int w = 0; w < max_key; ++w) {
                const auto & h = row[w];
                if (!h.count) break;
                if (h.count > rare || (w >= min_key && h.count > 1)) continue;
                for (int k = 0; k < h.count; ++k) keys.push_back({h.positions[k], w + 1, h.count});
                if (w + 1 >= min_key && h.count == 1) break;
            }
        }
        if (keys.empty()) return;
        std::sort(keys.begin(), keys.end(), [](const auto & a, const auto & b) {
            if ((a.width > min_key) != (b.width > min_key)) return a.width <= min_key;
            return a.end > b.end || (a.end == b.end && a.width > b.width);
        });
        keys.erase(std::unique(keys.begin(), keys.end(), [](const auto & a, const auto & b) {
            return a.end == b.end && (a.width > min_key) == (b.width > min_key);
        }), keys.end());

        // A repeated label or delimiter is risky when its continuations vary.
        // Collect only contexts following query keys, not a document-sized trie.
        std::unordered_map<uint64_t, alternatives> histogram;
        std::array<bool, 4096> relevant{};
        for (const auto & k : keys) {
            for (int d = 1; d <= span && k.end + d + 1 < n; ++d) {
                const int p = k.end + d;
                relevant[uint32_t(doc[p]) % relevant.size()] = true;
                histogram.emplace(cue(d == 1 ? -1 : doc[p-1], doc[p]), alternatives{});
            }
        }
        for (int i = 0; i + 1 < n; ++i) {
            if (!relevant[uint32_t(doc[i]) % relevant.size()]) continue;
            const auto count = [&](token prev) {
                auto it = histogram.find(cue(prev, doc[i]));
                if (it != histogram.end()) it->second.add(doc[i+1]);
            };
            count(-1);
            if (i) count(doc[i-1]);
        }
        // Long phrases are a fallback. If short keys are already selective,
        // extra boilerplate matches should not displace their evidence.
        bool have_short_key = false;
        for (const auto & k : keys) {
            if (have_short_key && k.width > min_key) break;
            for (int d = 1; d <= span && k.end + d + 1 < n; ++d) {
                const int p = k.end + d;
                if (!histogram.at(cue(d == 1 ? -1 : doc[p-1], doc[p])).ambiguous()) continue;
                const token * begin = doc + k.end + 1 - k.width;
                // Prioritize an unambiguous key only when its following
                // two-token context recurs. A lone separator is often just
                // punctuation following a value from a previous turn.
                if (k.count == 1 && k.width >= min_key && d >= 2 &&
                        std::search(q, q + query, begin, doc + p + 1) == q + query) {
                    have_short_key = k.width == min_key;
                    offsets.push_back(k.end + 1 - k.width);
                    offsets.push_back(p+1);
                }
                // Store shorter forms for the optional early-read control.
                // Normal decode waits for the complete ambiguous prefix.
                for (int ahead = 0; ahead <= 2 && ahead < d; ++ahead) {
                    const int length = k.width + d - ahead;
                    if (length < 3 || std::search(q, q + query, begin, begin + length) != q + query) continue;
                    rules.push_back({doc[p-ahead], p-ahead, length, ahead});
                }
                break;
            }
        }
        std::sort(rules.begin(), rules.end(), [](const rule & a, const rule & b) {
            return a.last < b.last;
        });
    }

public:
    // The caller provides only the committed prefix, even if more tokens are
    // present in the allocation. Rebuild on a new request or a rollback.
    decision next(uint64_t id, const token * history, int size, int tail, int generated, int batch,
                  bool early = false) {
        if (!id || !history || tail < query || size <= tail || generated < 1 || batch < 1 || batch > 64) {
            return {};
        }
        if (request != id || size != prompt || generated < last_generated) {
            *this = {};
            request = id;
            prompt = size;
            build(history, size, tail);
        }
        last_generated = generated;
        if (generated - latest < cooldown || generated - previous < budget_window) return {};
        const token * end = history + size + generated;
        const auto first = std::lower_bound(rules.begin(), rules.end(), end[-1],
                [](const rule & r, token t) { return r.last < t; });
        decision best;
        for (auto it = first; it != rules.end() && it->last == end[-1]; ++it) {
            const auto & r = *it;
            if ((!early && r.ahead) || r.ahead >= batch || r.length > generated || r.length < best.length) continue;
            if (!std::equal(end - r.length, end, history + r.end + 1 - r.length)) continue;
            const int boundary = r.end + r.ahead;
            if (std::find(used.begin(), used.end(), boundary) != used.end()) continue;
            if (r.length > best.length || r.ahead < best.ahead) best = {boundary, r.length, r.ahead};
        }
        return best;
    }

    // Charge only an override of an otherwise sparse, successfully evaluated
    // step. Initial dense rows, periodic refreshes and OOM retries cost nothing.
    void applied(decision d) {
        if (!d) return;
        previous = latest;
        latest = last_generated;
        used.push_back(d.boundary);
    }

    std::size_t count() const { return rules.size(); }
    const std::vector<int32_t> & anchors() const { return offsets; }
};
} // namespace dense_refresh
