#pragma once

#include "llama.h"

// This transient hint is set only while launching a DFlash2 noise block.
// A negative position clears the hint. Positions and saved KV remain intact.
extern "C" LLAMA_API void muse_38i_draft_question(llama_context * draft, llama_pos first);

// Run a second DFlash2 noise block into a caller-owned lattice using scratch KV.
extern "C" LLAMA_API bool muse_38j_draft_second(
        llama_context * draft, const llama_batch_ext * batch, llama_pos anchor, llama_pos first,
        float history_bias, float * lattice, size_t lattice_size);

extern "C" LLAMA_API bool muse_38kn_draft_lookahead(
        llama_context * draft, llama_pos base, llama_pos next, llama_token anchor, int32_t rows,
        float * lattice, size_t lattice_size);
