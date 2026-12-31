#pragma once

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__)
#define MUSE_38J_SPLIT_HD __host__ __device__
#else
#define MUSE_38J_SPLIT_HD
#endif

namespace muse38j_split {

enum class partition { all, resident, mapped };

constexpr int fit_slots(size_t scratch_bytes, size_t words_per_slot, int requested, int partitions) {
    const size_t available = scratch_bytes/sizeof(float)/words_per_slot/partitions;
    return available < size_t(requested) ? int(available) : requested;
}

// Each tile's denominator and numerator are relative to its own maximum.
// The denominator of an empty tile is zero, even if every tile is empty.
MUSE_38J_SPLIT_HD inline float mass_scale(float tile_max, float tile_mass, float maximum) {
    return tile_mass > 0.0f ? expf(tile_max - maximum) : 0.0f;
}

MUSE_38J_SPLIT_HD inline float inverse_mass(float mass) {
    return mass > 0.0f ? 1.0f/mass : 0.0f;
}

} // namespace muse38j_split

#undef MUSE_38J_SPLIT_HD
