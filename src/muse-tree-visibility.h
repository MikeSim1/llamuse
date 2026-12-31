#pragma once

#include <array>
#include <cstdint>

// One word per physical key row. Bit i answers whether query i sees this row.
namespace muse_visibility {
struct tree {
    static constexpr int max_rows = 32;
    static constexpr int max_depth = 15;

    std::array<uint32_t, max_rows> ancestors{};
    std::array<uint32_t, max_depth + 2> earlier{};
    int32_t anchor;

    tree(const int * parent, const int * depth, int width, int32_t anchor) : anchor(anchor) {
        for (int row = 0; row < width; ++row) {
            const uint32_t bit = uint32_t(1) << row;
            for (int key = row; key >= 0; key = parent[key]) {
                ancestors[key] |= bit;
            }
            earlier[depth[row] + 1] |= bit;
        }
        for (int level = 1; level <= max_depth + 1; ++level) {
            earlier[level] |= earlier[level - 1];
        }
    }

    uint32_t before(int64_t pos) const {
        if (pos <= anchor) {
            return 0;
        }
        if (pos > int64_t(anchor) + max_depth) {
            return earlier.back();
        }
        return earlier[pos - anchor];
    }

    uint32_t history(int32_t pos, uint32_t window) const {
        const uint32_t causal = ~before(pos);
        return causal & (window ? before(int64_t(pos) + window) : earlier.back());
    }
};
}
