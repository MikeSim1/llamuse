#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

// Optional exact-token hints for sparse decoding. Never inspect the current
// microbatch. Its other tokens may be rejected speculative continuations.
struct muse_term_pages {
    static constexpr int page_rows = 256;
    static constexpr int first_history = 4096;
    static constexpr int tail_rows = 8192;
    static constexpr int window = 256;
    static constexpr int max_pinned = 16;
    static constexpr int phrase_window = 64;
    static constexpr int phrase_len = 8;

    static int first_bit(uint64_t mask) {
#if defined(_MSC_VER) && defined(_M_X64)
        unsigned long bit;
        _BitScanForward64(&bit, mask);
        return int(bit);
#elif defined(__GNUC__) || defined(__clang__)
        return __builtin_ctzll(mask);
#else
        int bit = 0;
        while (!(mask & 1)) { ++bit; mask >>= 1; }
        return bit;
#endif
    }

    int anchor = -1;
    int count = 0;
    int32_t ids[max_pinned] = {};

    void reset() {
        anchor = -1;
        count = 0;
    }

    void invalidate(int first, int length) {
        if (length < 0 || first < anchor) reset();
    }

    template<typename Read>
    void select(int first, int nq, int width, int limit, Read token) {
        if (first < first_history+tail_rows || first < width-tail_rows || first >= width ||
            width <= 65536 || width > 1048576 || nq < 1 || nq > 8 || limit <= 0) {
            reset();
            return;
        }
        // Reuse only for an uninterrupted continuation of the same history.
        if (anchor >= 0 && first >= anchor && first-anchor < window) return;
        reset();
        anchor = first;
        const int end = (first-tail_rows)/page_rows;
        const int begin = first_history/page_rows;
        if (end <= begin) return;

        // A temporary lookup covers only IDs in the query. No persistent
        // token index is needed. The caller rejects gaps and foreign slots.
        constexpr int max_vocab = 1 << 18;
        std::vector<int16_t> lookup(max_vocab, -1);
        constexpr int max_terms = window+(phrase_len-1)*phrase_window;
        std::array<float, max_terms> weight{};
        std::array<std::vector<int>, max_terms> postings;
        std::array<uint64_t, window> positions{};
        int size = 0;
        for (int back = 1; back <= window; ++back) {
            const auto id = token(first-back);
            if (id < 0 || id >= max_vocab) continue;
            if (lookup[id] < 0) {
                lookup[id] = int16_t(size);
                weight[size++] = 64.0f/(64+back);
            }
            if (back <= phrase_window) positions[lookup[id]] |= uint64_t(1) << (back-1);
        }
        if (!size) return;

        const int max_docs = std::max(4, (end-begin)/16);
        auto add = [&](int index, int page) {
            auto & pages = postings[index];
            if (int(pages.size()) <= max_docs && (pages.empty() || pages.back() < page)) {
                pages.push_back(page);
            }
        };
        // Shift the previous token's matches one step toward the end of
        // the query. This also catches identifiers split into common tokens.
        // Every bit refers to a concrete token offset, with no hash collisions.
        std::array<uint64_t, phrase_len> seen{};
        std::array<uint64_t, phrase_len> eligible;
        eligible.fill(~uint64_t(0));
        for (int page = begin; page < end; ++page) {
            auto unused = eligible;
            for (int i = page*page_rows; i < (page+1)*page_rows; ++i) {
                const auto id = token(i);
                const int slot = id >= 0 && id < max_vocab ? lookup[id] : -1;
                if (slot >= 0) add(slot, page);
                uint64_t bits = slot < 0 ? 0 : positions[slot];
                if (!bits) {
                    seen.fill(0);
                    continue;
                }
                for (int k = phrase_len-1; k >= 1; --k) {
                    seen[k] = (seen[k-1] >> 1) & bits;
                    auto matches = seen[k] & unused[k];
                    unused[k] &= ~matches;
                    while (matches) {
                        int back = first_bit(matches);
                        int index = window+(k-1)*phrase_window+back;
                        weight[index] = (k+1)*64.0f/(65+back);
                        add(index, (i-k)/page_rows);
                        add(index, page);
                        if (int(postings[index].size()) > max_docs) eligible[k] &= ~(uint64_t(1) << back);
                        matches &= matches-1;
                    }
                }
                seen[0] = bits;
            }
        }

        // Favor tokens and phrases that occur in few historical pages.
        // Repeated matches of the same feature on a page score only once.
        std::vector<float> score(end, 0.0f);
        for (int term = 0; term < max_terms; ++term) {
            const int freq = int(postings[term].size());
            if (!freq || freq > max_docs) continue;
            const float value = weight[term]/float(freq*freq);
            for (int page : postings[term]) score[page] += value;
        }
        std::vector<int> candidates;
        for (int page = begin; page < end; ++page) if (score[page] > 0.0f) candidates.push_back(page);
        count = std::min({max_pinned, limit, int(candidates.size())});
        std::partial_sort(candidates.begin(), candidates.begin()+count, candidates.end(),
                [&](int a, int b) { return score[a] == score[b] ? a > b : score[a] > score[b]; });
        std::copy_n(candidates.begin(), count, ids);
    }
};

