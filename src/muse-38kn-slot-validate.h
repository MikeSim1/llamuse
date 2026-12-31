#pragma once

#include "llama-kv-cells.h"
#include "llama-cparams.h"
#include "llama-io.h"
#include "muse-38kn-slot-format.h"

#include <vector>

namespace muse38kn_slot {

inline void validate_text_cells(llama_io_read_i & io, uint32_t cells, uint32_t position_limit,
        uint32_t vocab, bool has_extensions) {
    require(cells <= position_limit, "shared KV cell count exceeds the context");
    std::vector<bool> seen(position_limit);
    llama_seq_id source = -1;
    for (uint32_t i = 0; i < cells; ++i) {
        llama_pos pos;
        uint32_t count;
        io.read(&pos, sizeof(pos));
        io.read(&count, sizeof(count));
        require(pos >= 0 && uint32_t(pos) < position_limit && !seen[pos], "invalid shared KV text position");
        require(count == 1, "invalid shared KV sequence count");
        seen[pos] = true;
        if (has_extensions) {
            llama_kv_cell_ext ext;
            io.read(&ext, sizeof(ext));
            require(ext.tok == LLAMA_TOKEN_NULL || (ext.tok >= 0 && uint32_t(ext.tok) < vocab),
                    "invalid shared KV cell token");
        }
        llama_seq_id seq;
        io.read(&seq, sizeof(seq));
        require(seq >= 0 && seq < LLAMA_MAX_SEQ && (i == 0 || seq == source),
                "invalid shared KV source sequence");
        source = seq;
    }
}

} // namespace muse38kn_slot
