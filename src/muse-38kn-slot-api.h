#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>

namespace muse38kn_slot {

using validate_prompt = bool (*)(const llama_token *, size_t, void *);

struct restore_options {
    bool * target_touched = nullptr;
    validate_prompt validate_tokens = nullptr;
    void * user_data = nullptr;
    bool text_only = false;

    bool valid(const llama_token * tokens, size_t count) const {
        return !validate_tokens || validate_tokens(tokens, count, user_data);
    }

    void begin_target_restore() const {
        if (target_touched) {
            *target_touched = true;
        }
    }
};

} // namespace muse38kn_slot

extern "C" {
LLAMA_API size_t muse_38kn_slot_model_identity(const llama_model *, uint64_t * destination, size_t capacity);
LLAMA_API size_t muse_38kn_slot_restore(llama_context *, const char * path, llama_seq_id,
        llama_token * tokens, size_t token_capacity, size_t * token_count,
        const muse38kn_slot::restore_options *);
}
