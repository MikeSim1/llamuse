#pragma once

#include <cstdint>

namespace muse38g {

// Bound the resident attention mask to 32 MiB and keep both 256-row
// microbatches clear of the boundary where the host-KV path starts.
constexpr bool resident_prefill_256(int64_t start, uint32_t tokens, bool prompt) {
    return prompt && (tokens == 256 || tokens == 512) &&
           start >= 256 && start <= 65536 - tokens;
}

// Do not cross the resident/mapped transition within one batch. Bound
// the mapped FP16 mask to 256 queries x 262144 keys (128 MiB).
constexpr bool mapped_prefill_256(int64_t start, uint32_t tokens, bool prompt) {
    return prompt && (tokens == 256 || tokens == 512) &&
           start >= 65536 && start <= 262144 - tokens;
}

} // namespace muse38g
