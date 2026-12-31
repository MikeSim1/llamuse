#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

// 38k-next is opt-in. Missing or malformed masks leave the parent runtime intact.
namespace muse38kn {
constexpr std::uint64_t all_features = (UINT64_C(1) << 36) - 1;
inline std::uint64_t parse_mask(const char * master, const char * s) {
    if (!master || std::strcmp(master, "1") || !s || !*s) return 0;
    std::uint64_t m = 0;
    for (int i = 0; s[i]; ++i) {
        if (i == 9) return 0;
        unsigned ch = static_cast<unsigned char>(s[i]);
        if      (ch >= '0' && ch <= '9') m = (m << 4) | (ch - '0');
        else if (ch >= 'a' && ch <= 'f') m = (m << 4) | (ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') m = (m << 4) | (ch - 'A' + 10);
        else return 0;
    }
    return m;
}
inline std::uint64_t mask() {
    static const auto m = parse_mask(std::getenv("MUSE_38KN"), std::getenv("MUSE_38KN_MASK"));
    return m;
}
inline bool enabled(int feature) {
    return feature >= 1 && feature <= 36 && (mask() & (UINT64_C(1) << (feature - 1))) != 0;
}
inline bool validate() {
    static const bool v = []{
        const char * s = std::getenv("MUSE_38KN_VALIDATE");
        return s && std::strcmp(s, "1") == 0;
    }();
    return v && mask() != 0;
}
} // namespace muse38kn
