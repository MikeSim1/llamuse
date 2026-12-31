#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#    define MUSE38KN_HD __host__ __device__
#else
#    define MUSE38KN_HD
#endif

namespace muse38kn::prefill {
constexpr int threads_128_tile = 128;
constexpr int tokens_128_tile = 128;
constexpr uint64_t workspace_headroom = UINT64_C(384) << 20;

// Leave the mask within 32 MiB and the entire append in the existing SWA cache.
constexpr bool resident_512(int64_t start, uint32_t tokens, bool prompt, uint32_t swa_cells) {
    return prompt && tokens == 512 && start >= 256 && start <= 32768 - 512 &&
           start + 512 <= swa_cells;
}

// A 512-query prompt uses the single-ubatch, 256-row attention padding.
constexpr bool resident_extent(uint32_t current_rows, uint32_t new_last_slot, uint32_t prefix_rows) {
    constexpr uint32_t limit = 32768;
    constexpr uint32_t alignment = 256;
    if (current_rows > limit || new_last_slot >= limit) return false;
    const uint32_t padded = (new_last_slot/alignment + 1)*alignment;
    return current_rows <= prefix_rows && padded <= prefix_rows;
}

constexpr bool projection_width(int64_t n) {
    return n == 256 || n == 512;
}

MUSE38KN_HD constexpr int panel_tile(int tile, int warp) {
    return tile * 2 + (warp >> 1);
}

MUSE38KN_HD constexpr int panel_pair(int warp, int pair) {
    return (warp & 1) * 2 + pair;
}

template<typename T>
struct vector4 {
    T x, y, z, w;
};

template<typename T>
MUSE38KN_HD constexpr vector4<T> hadamard4(vector4<T> p) {
    const T s0 = p.x + p.y;
    const T s1 = p.z + p.w;
    const T d0 = p.x - p.y;
    const T d1 = p.z - p.w;
    return {s0 + s1, d0 + d1, s0 - s1, d0 - d1};
}

MUSE38KN_HD constexpr int signed_byte(uint32_t word, int byte) {
    const int value = int((word >> (8 * byte)) & 255u);
    return (value ^ 128) - 128;
}

// IQ3_S and halved IQ3_XXS codebook vectors have absolute sums <= 42 and <= 81.
MUSE38KN_HD constexpr uint32_t rotate_iq3_word(uint32_t word) {
    const auto q = hadamard4(vector4<int>{
        signed_byte(word, 0), signed_byte(word, 1),
        signed_byte(word, 2), signed_byte(word, 3),
    });
    return (uint32_t(q.x) & 255u) | ((uint32_t(q.y) & 255u) << 8) |
           ((uint32_t(q.z) & 255u) << 16) | ((uint32_t(q.w) & 255u) << 24);
}
} // namespace muse38kn::prefill

#undef MUSE38KN_HD
