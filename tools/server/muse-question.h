#pragma once
#include "../../ggml/src/muse-38kn-question.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// In the full-decode profile the GPU reads every active global row for
// splitting the tail into complete observation tiles. Split only uncached
// prompt rows, never a speculative batch. OOM retries may use smaller tiles.
namespace muse_question {
constexpr int32_t tail = 128;
constexpr int32_t width = 8;

inline bool enable_38c() {
    static const bool enable = [] {
        const char * v = std::getenv("MUSE_LC_38C");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enable;
}

inline int32_t min_context() {
    static const int32_t threshold = [] {
        const char * v = std::getenv("MUSE_LC_38C_MIN_CONTEXT");
        char * end = nullptr;
        const long n = v ? std::strtol(v, &end, 10) : 0;
        return end && *end == 0 && n >= 4096 && n <= 1048576 && n % 256 == 0 ? int32_t(n) : 65536;
    }();
    return threshold;
}

inline int32_t chunk(int32_t requested, int64_t remaining, int32_t max_rows = width) {
    if (requested < 1 || remaining < requested) return requested;
    if (remaining <= tail) {
        return max_rows > width ? muse38kn::question::tile(requested, remaining, max_rows,
                muse38kn::question::window()) : std::min(requested, width);
    }
    if (remaining - tail < requested) return int32_t(remaining - tail);
    return requested;
}
inline int observation_limit(bool use_38c, bool context_shift, bool supported_model, uint32_t ubatch) {
    if (!use_38c || context_shift || !supported_model || !muse38kn::enabled(21)) return width;
    static const bool direct = [] {
        const char * mode = std::getenv("MUSE_KV_DIRECT");
        return mode && std::strcmp(mode, "10") == 0;
    }();
    return direct ? int(std::min(ubatch, uint32_t(muse38kn::question::wide))) : width;
}

using attention_phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);

class attention_phase {
public:
    attention_phase(attention_phase_fn set, uint64_t request, int64_t remaining, int64_t generated, int32_t batch)
        : set(set) {
        if (set) {
            set(request, remaining, generated, batch);
        }
    }

    ~attention_phase() {
        if (set) {
            set(0, -1, 0, 0);
        }
    }

    attention_phase(const attention_phase &) = delete;
    attention_phase & operator=(const attention_phase &) = delete;

private:
    attention_phase_fn set;
};
} // namespace muse_question
