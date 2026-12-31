#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace muse38g {

inline bool accepts_prepared_width(int32_t reserved, int32_t original, int32_t chosen, bool allow_shorter) {
    return chosen > 0 && chosen <= reserved &&
            (chosen >= original || (allow_shorter && original == 16 && chosen == 8));
}

template<class Batch, class Position, class Token>
bool prepare_verify_batch(Batch * batch, Position first, Token anchor, int32_t count) {
    if (!batch || first < 0 || count < 1 || count > 32 || size_t(count) > batch->n_tokens_max ||
            count - 1 > std::numeric_limits<Position>::max() - first ||
            anchor < 0 || anchor >= batch->n_vocab || batch->n_seq_max != 1) {
        return false;
    }
    if (batch->tokens.size() > size_t(count)) {
        batch->tokens.resize(count);
    }
    while (batch->tokens.size() < size_t(count)) {
        const int32_t idx = batch->add_token(0);
        if (idx < 0) {
            return false;
        }
        batch->tokens[idx].output = true;
    }
    for (int32_t i = 0; i < count; ++i) {
        batch->tokens[i].pos[0] = first + i;
        batch->tokens[i].id = anchor;
    }
    return true;
}

template<class Batch, class Token>
bool bind_verify_batch(Batch * batch, const Token * ids, int32_t count) {
    if (!batch || !ids || count < 1 || size_t(count) > batch->tokens.size()) {
        return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= batch->n_vocab) {
            return false;
        }
    }
    batch->tokens.resize(count);
    for (int32_t i = 0; i < count; ++i) {
        batch->tokens[i].id = ids[i];
    }
    return true;
}

} // namespace muse38g
