#pragma once

#include "llama.h"

extern "C" {
    LLAMA_API bool muse_38g_hidraft_available(llama_context * draft);
    LLAMA_API void muse_38g_hidraft_set_request(llama_context * target, uint64_t request);
    LLAMA_API void muse_38g_hidraft_archive(llama_context * draft, llama_seq_id seq, llama_pos first, llama_pos end);
    LLAMA_API bool muse_38g_hidraft_stage(llama_context * draft, llama_context * target, llama_seq_id seq, llama_pos anchor);
    LLAMA_API void muse_38g_hidraft_prefetch(llama_context * draft, llama_context * target, llama_seq_id seq, llama_pos anchor);
    LLAMA_API void muse_38g_hidraft_unstage(llama_context * draft);
}
