#pragma once
// Process-scoped controls. The 38g binary can replay the 38f reference with
// the master switch absent. No model metadata or request can opt into this.
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>

namespace muse38g {
inline bool flag_one(const char * name) {
    const char * s = std::getenv(name);
    return s && s[0] == '1' && s[1] == 0;
}
inline bool active() {
    static const bool on = flag_one("MUSE_38G") && flag_one("MUSE_38F_GSQ") &&
        !std::getenv("MUSE_38C_FASTPP") && !std::getenv("MUSE_38E_TREE");
    return on;
}
inline bool enabled(const char * key) {
    return active() && flag_one(key);
}
inline int integer(const char * key, int fallback, int lower, int upper) {
    const char * value = active() ? std::getenv(key) : nullptr;
    if (!value || !*value) return fallback;
    const int saved = errno;
    char * end = nullptr;
    errno = 0;
    const long n = std::strtol(value, &end, 10);
    const bool valid = errno == 0 && end && *end == 0 && n >= lower && n <= upper;
    errno = saved;
    return valid ? int(n) : fallback;
}
} // namespace muse38g
