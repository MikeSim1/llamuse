#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace muse38kn_weight {

constexpr int tile_rows = 16;
constexpr int mode_id = 10;
constexpr uint32_t mmvq_stride_flag = 1u << 31;

#if defined(__CUDACC__)
#define MUSE38KN_LAYOUT_FN __host__ __device__
#else
#define MUSE38KN_LAYOUT_FN
#endif

// Keep enough adjacent K blocks to make every row fragment four-byte aligned.
MUSE38KN_LAYOUT_FN constexpr int grouped_units(int unit_bytes) {
    return unit_bytes % 4 == 0 ? 1 : 2;
}

template<int Group>
MUSE38KN_LAYOUT_FN constexpr int packed_block_index(int unit, int row, int stride) {
    return (row/tile_rows)*tile_rows*stride + (unit/Group)*tile_rows*Group +
           (row%tile_rows)*Group + unit%Group;
}

struct layout {
    int rows;
    int units;
    int unit_bytes;
    int grouped;
    int strip_bytes;

    constexpr bool valid() const {
        return rows > 0 && rows % tile_rows == 0 && units > 0 && unit_bytes > 0 && unit_bytes <= 256 &&
               unit_bytes % 2 == 0 && grouped == grouped_units(unit_bytes) &&
               units % grouped == 0 && strip_bytes == unit_bytes * grouped &&
               size_t(rows) <= (std::numeric_limits<size_t>::max)() / size_t(units) / size_t(unit_bytes);
    }

    MUSE38KN_LAYOUT_FN constexpr size_t bytes() const {
        return size_t(rows) * units * unit_bytes;
    }

    MUSE38KN_LAYOUT_FN constexpr size_t packed_strip(int row, int strip) const {
        const size_t tile = row / tile_rows;
        const size_t lane = row % tile_rows;
        return ((tile * (units/grouped) + strip) * tile_rows + lane) * strip_bytes;
    }

    MUSE38KN_LAYOUT_FN constexpr size_t packed_unit(int row, int unit) const {
        return packed_strip(row, unit/grouped) + (unit%grouped)*unit_bytes;
    }

    MUSE38KN_LAYOUT_FN constexpr size_t canonical_strip(int row, int strip) const {
        return size_t(row)*units*unit_bytes + size_t(strip)*strip_bytes;
    }
};

constexpr layout make(int rows, int units, int unit_bytes) {
    const int grouped = grouped_units(unit_bytes);
    return {rows, units, unit_bytes, grouped, unit_bytes > 0 && unit_bytes <= 256 ? unit_bytes * grouped : 0};
}

inline bool relayout(const layout & map, const void * input, void * output, size_t bytes, bool native_dst) {
    if (!map.valid() || !input || !output || input == output || bytes != map.bytes()) {
        return false;
    }
    const auto a = reinterpret_cast<uintptr_t>(input), b = reinterpret_cast<uintptr_t>(output);
    if ((a < b ? b-a : a-b) < bytes) {
        return false;
    }
    const auto * src = static_cast<const uint8_t *>(input);
    auto * dst = static_cast<uint8_t *>(output);
    const int strips = map.units / map.grouped;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(map.rows >= 1024) num_threads(6)
#endif
    for (int tile = 0; tile < map.rows / tile_rows; ++tile) {
        for (int strip = 0; strip < strips; ++strip) {
            for (int lane = 0; lane < tile_rows; ++lane) {
                const int row = tile * tile_rows + lane;
                const auto packed = map.packed_strip(row, strip);
                const auto canonical = map.canonical_strip(row, strip);
                std::memcpy(dst + (native_dst ? packed : canonical),
                            src + (native_dst ? canonical : packed), map.strip_bytes);
            }
        }
    }
    return true;
}

inline bool pack(const layout & map, const void * input, void * output, size_t bytes) {
    return relayout(map, input, output, bytes, true);
}

inline bool unpack_host(const layout & map, const void * input, void * output, size_t bytes) {
    return relayout(map, input, output, bytes, false);
}

// Arithmetic reference for the signed byte lookup used by the CUDA tile.
constexpr uint64_t sign_mask(uint8_t index) {
    index &= 127u;
    unsigned parity = unsigned(index) ^ (unsigned(index)>>4);
    parity ^= parity >> 2;
    parity ^= parity >> 1;
    const unsigned expanded = unsigned(index) | ((parity & 1u) << 7);
    uint64_t bits = 0;
    for (int lane = 0; lane < 8; ++lane) {
        bits |= uint64_t((expanded & (1u << lane)) != 0 ? 255u : 0u) << (8*lane);
    }
    return bits;
}

#undef MUSE38KN_LAYOUT_FN
} // namespace muse38kn_weight
