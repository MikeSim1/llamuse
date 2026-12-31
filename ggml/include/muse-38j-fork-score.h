#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MUSE38J_FORK_HD __host__ __device__
#else
#define MUSE38J_FORK_HD
#endif

namespace muse38j {

inline constexpr int fork_max_context = 3;
inline constexpr int fork_max_edge_depth = 15;
inline constexpr int fork_window_size = 256;
// Each stored n-gram needs at least two observations for its context length.
inline constexpr int fork_profile_capacity = fork_max_context * fork_window_size / 2;
inline constexpr float fork_max_evidence = 1.38629436f;

struct fork_key {
    int length;
    std::int32_t context[fork_max_context];
    std::int32_t candidate;
};

struct fork_entry {
    fork_key key;
    float evidence;
};

// Transported as one immutable snapshot to the CPU and CUDA tree builders.
struct fork_profile {
    int size;
    std::int32_t anchor;
    int prefix_size;
    std::int32_t prefix[fork_max_context - 1];
    fork_entry entries[fork_profile_capacity];
};

MUSE38J_FORK_HD inline bool fork_key_less(const fork_key & lhs, const fork_key & rhs) {
    if (lhs.length != rhs.length) {
        return lhs.length < rhs.length;
    }
    for (int i = 0; i < fork_max_context; ++i) {
        if (lhs.context[i] != rhs.context[i]) {
            return lhs.context[i] < rhs.context[i];
        }
    }
    return lhs.candidate < rhs.candidate;
}

MUSE38J_FORK_HD inline bool fork_same_context(const fork_key & lhs, const fork_key & rhs) {
    if (lhs.length != rhs.length) {
        return false;
    }
    for (int i = 0; i < fork_max_context; ++i) {
        if (lhs.context[i] != rhs.context[i]) {
            return false;
        }
    }
    return true;
}

// Return -1 for an unsupported context, or zero when it supports a different candidate.
MUSE38J_FORK_HD inline float fork_evidence(const fork_profile & profile, const fork_key & key) {
    int first = 0;
    int last = profile.size;
    while (first < last) {
        const int middle = first + (last - first) / 2;
        if (fork_key_less(profile.entries[middle].key, key)) {
            first = middle + 1;
        } else {
            last = middle;
        }
    }
    if (first < profile.size && fork_same_context(profile.entries[first].key, key)) {
        const auto & entry = profile.entries[first];
        return entry.key.candidate == key.candidate &&
                entry.evidence > 0.0f && entry.evidence <= fork_max_evidence ? entry.evidence : 0.0f;
    }
    return first > 0 && fork_same_context(profile.entries[first - 1].key, key) ? 0.0f : -1.0f;
}

// The path ends at the outgoing edge's parent. Its first token is the
// verified anchor, and divergence_depth is the last off-primary edge.
MUSE38J_FORK_HD inline float fork_multiplier(
        const fork_profile & profile, const std::int32_t * path, int depth,
        int divergence_depth, std::int32_t candidate) {
    if (profile.size <= 0 || profile.size > fork_profile_capacity ||
            profile.prefix_size < 0 || profile.prefix_size >= fork_max_context ||
            !path || depth < 2 || depth > fork_max_edge_depth ||
            divergence_depth <= 0 || divergence_depth >= depth ||
            profile.anchor < 0 || path[0] != profile.anchor || candidate < 0) {
        return 1.0f;
    }
    // The draft's predecessor estimate regains trust as the new branch grows.
    const int distance = depth - divergence_depth;
    const float strength = (0.7f + 0.01f * (depth - 2)) / (1.0f + 0.3f * (distance - 1));
    for (int length = fork_max_context; length > 0; --length) {
        if (length > depth + profile.prefix_size) {
            continue;
        }
        fork_key key{length, {}, candidate};
        for (int i = 0; i < length; ++i) {
            const int index = depth - length + i;
            key.context[i] = index < 0 ? profile.prefix[profile.prefix_size + index] : path[index];
            if (key.context[i] < 0) {
                return 1.0f;
            }
        }
        const float evidence = fork_evidence(profile, key);
        if (evidence >= 0.0f) {
            return 1.0f + strength * evidence;
        }
    }
    return 1.0f;
}

} // namespace muse38j

#undef MUSE38J_FORK_HD
