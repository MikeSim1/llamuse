#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace draft_prefix {
// Backward chains preserve the original newest-first comparison order.
// Positions are local to the fixed, text-only prompt of one request.
class index {
    std::vector<uint32_t> heads;
    std::vector<uint32_t> previous;

    size_t bucket(const int32_t * tail, int32_t last) const {
        uint32_t x = uint32_t(tail[0]);
        x = x*16777619u ^ uint32_t(tail[1]);
        x = x*16777619u ^ uint32_t(tail[2]);
        x = x*16777619u ^ uint32_t(last);
        return (x ^ (x >> 16)) & (heads.size()-1);
    }
public:
    void reset() { heads.clear(); previous.clear(); }
    bool empty() const { return heads.empty(); }
    void build(const int32_t * tokens, size_t n) {
        size_t slots = 256;
        while (slots < n) slots *= 2;
        heads.assign(slots, 0);
        previous.resize(n);
        for (size_t end=4; end+7<=n; ++end) {
            auto & head = heads[bucket(tokens+end-4, tokens[end-1])];
            previous[end] = head;
            head = uint32_t(end);
        }
    }
    size_t first(const int32_t * tail, int32_t last) const {
        return heads[bucket(tail,last)];
    }
    size_t next(size_t end) const { return previous[end]; }
};
} // namespace draft_prefix
