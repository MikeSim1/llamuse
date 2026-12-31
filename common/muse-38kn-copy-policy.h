#pragma once

#include <algorithm>
#include <cstddef>

namespace muse38kn {

inline bool valid_copy_depth(std::size_t depth, int limit) {
    return (depth == 7 || depth == 15) && limit >= int(depth);
}

inline bool prefer_native_copy(std::size_t native, std::size_t local, int limit) {
    // Preserve wider native matches, including the 31- and 63-token tiers.
    // At equal depth, the local span can use the copy-specific verifier.
    return !valid_copy_depth(local, limit) || std::min(native, std::size_t(limit)) > local;
}

} // namespace muse38kn
