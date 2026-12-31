#pragma once

#include <cstdint>
#include <cstdlib>

namespace muse_recycle {
inline constexpr int top_k = 4;

struct item {
    int32_t id;
    float logit;
};

struct top_row {
    int32_t count;
    item data[top_k];
};

inline bool flag_one(const char * key) {
    const char * value = std::getenv(key);
    return value && value[0] == '1' && value[1] == '\0';
}

inline bool enabled() {
    static const bool active = flag_one("MUSE_38J") && flag_one("MUSE_38J_RECYCLE");
    return active;
}

inline bool validation() {
    static const bool active = enabled() && flag_one("MUSE_38J_VALIDATE");
    return active;
}
}
