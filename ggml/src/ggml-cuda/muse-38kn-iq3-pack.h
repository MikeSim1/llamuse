#pragma once

#include <cstdint>

namespace muse38kn::iq3 {

constexpr int weight_rows = 16;
constexpr int reduction_rows = 256;
constexpr int tile_words = 392;
constexpr int tile_bytes = tile_words * sizeof(uint32_t);
static_assert(tile_bytes == 98 * weight_rows);
static_assert(tile_bytes % 16 == 0);

#if defined(__CUDACC__)
#define MUSE38KN_IQ3_HD __host__ __device__
#else
#define MUSE38KN_IQ3_HD
#endif

template<int Word>
MUSE38KN_IQ3_HD constexpr int word_offset(int lane) {
    static_assert(0 <= Word && Word < 12);
    if constexpr (Word < 8) {
        return 24 + 128 * (Word / 4) + lane * 4 + Word % 4;
    } else if constexpr (Word < 11) {
        return 280 + 32 * (Word - 8) + lane;
    } else {
        return 376 + lane / 2;
    }
}

template<int Word>
MUSE38KN_IQ3_HD constexpr uint32_t weight_word(const uint32_t * tile, int lane) {
    const uint32_t v = tile[word_offset<Word>(lane)];
    if constexpr (Word == 11) {
        return (v >> (16 * (lane & 1))) & 0xffffu;
    } else {
        return v;
    }
}

template<int Code>
MUSE38KN_IQ3_HD constexpr uint32_t code(const uint32_t * tile, int lane) {
    static_assert(0 <= Code && Code < 16);
    constexpr int first = 23 * Code / 32;
    constexpr int shift = 23 * Code % 32;
    const uint32_t lo = weight_word<first>(tile, lane) >> shift;
    if constexpr (shift > 9) {
        const uint32_t hi = weight_word<first + 1>(tile, lane) << (32 - shift);
        return (lo | hi) & 0x7fffffu;
    } else {
        return lo & 0x7fffffu;
    }
}

constexpr uint32_t sign_grid(uint32_t magnitude, uint32_t sign) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (magnitude >> (8 * i)) & 255u;
        const uint32_t value = (sign & (1u << i)) ? (0u - b) & 255u : b;
        out |= value << (8 * i);
    }
    return out;
}

struct signed_lut {
    uint32_t values[16][256];
};

constexpr signed_lut build_lut() {
    const uint32_t grid[256] = {
#include "xx-table.inc"
    };
    signed_lut lut{};
    for (int sign = 0; sign < 16; ++sign) {
        for (int index = 0; index < 256; ++index) {
            lut.values[sign][index] = sign_grid(grid[index], sign);
        }
    }
    return lut;
}

#undef MUSE38KN_IQ3_HD

} // namespace muse38kn::iq3
