#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace muse38i {

inline bool prefill_enabled() {
    static const bool enabled = [] {
        const char * profile = std::getenv("MUSE_38I");
        const char * prefill = std::getenv("MUSE_38I_PREFILL");
        return profile && prefill && std::strcmp(profile, "1") == 0 &&
                std::strcmp(prefill, "1") == 0;
    }();
    return enabled;
}

constexpr bool long_prefill_256(int64_t start, uint32_t tokens, bool prompt) {
    return prompt && (tokens == 256 || tokens == 512) &&
           start >= 262144 && start <= 1048576 - int64_t(tokens);
}

} // namespace muse38i
