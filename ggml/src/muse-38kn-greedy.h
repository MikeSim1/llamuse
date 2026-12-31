#pragma once

#include <cstdint>
#include "muse-38kn-burst.h"

namespace muse38kn_burst {

// Owned by one llama_context, never by a CUDA graph or a shared tensor.
// A set bit means that the raw row still lives in the device snapshot.
// Restoring an individual row transfers ownership back to the ordinary
// logits array, which a logits processor may subsequently edit in place.
struct greedy_rows {
    void * device = nullptr;
    void * stream = nullptr;
    int32_t * host = nullptr;
    int capacity = 0;
    int cooldown = 0;
    uint64_t live = 0;
    void (*release)(greedy_rows &) = nullptr;
    void (*restore)(greedy_rows &, float *, int) = nullptr;

    static constexpr uint64_t prefix(int n) {
        return n >= max_rows ? UINT64_MAX : n <= 0 ? 0 : (UINT64_C(1) << n) - 1;
    }

    int winner(int i) const {
        if (!host || i < 0 || i >= capacity || i >= max_rows || !(live & (UINT64_C(1) << i))) return -1;
        const int id = host[i];
        return id >= 0 && id < muse38kn_rounds::vocabulary ? id : -1;
    }
};

using save_greedy = bool (*)(ggml_backend *, const ggml_tensor *, const choices *, greedy_rows &);
inline constexpr const char * save_symbol = "muse_38kn_burst_greedy_v1";

} // namespace muse38kn_burst
