#pragma once

#include "llama.h"
#include <array>
#include <stdexcept>
#include "../../ggml/src/muse-38kn-burst.h"

extern "C" LLAMA_API bool muse_38kn_burst_supported();
extern "C" LLAMA_API bool muse_38kn_burst_scope(llama_context *, const muse38kn_rounds::session *);
extern "C" LLAMA_API bool muse_38kn_burst_receipt(llama_context *, muse38kn_rounds::receipt *);
extern "C" LLAMA_API int muse_38kn_burst_rows(llama_context *);
extern "C" LLAMA_API bool muse_38kn_burst_relabel(llama_context *, const muse38kn_rounds::receipt *, llama_pos, int);

namespace muse38kn_burst {
// All inputs are reserved up front. The receipt limits the rows that may
// reach sampling and DFlash, while rollback still uses the original width.
enum source { external_copy, native_ngram, linear_dflash2, source_count };

template<class RowIndex, class Proposal, class Input>
inline bool valid_chain(int width, int64_t position, int remaining,
                        const RowIndex & indices, const Proposal & draft, const Input & tokens) {
    if (!width_ok(width) || position < 1 || position > 32768 - width ||
            (remaining >= 0 && remaining < width) || int(indices.size()) != width ||
            int(tokens.size()) != width || int(draft.size()) != width - 1) return false;
    for (int i = 0; i < width; ++i) {
        if (indices[i] != i || tokens[i].pos[0] != position + i || (i && tokens[i].id != draft[i - 1])) {
            return false;
        }
    }
    return true;
}

inline int checked_receipt(int proposed, int verified) {
    if (!width_ok(proposed) || verified < 0 || verified > proposed || verified % rows) {
        throw std::runtime_error("invalid Muse CUDA verification receipt");
    }
    return verified ? verified : proposed;
}

// Include only committed history. The prompt store already contains the entire
// proposed span, which must never be its own evidence for a replacement.
template<class History, class Input, class Allowed>
inline bool prepare_session(muse38kn_rounds::session & plan, uint64_t request,
                            const History & history, const Input & tokens, const Allowed & allowed) {
    using namespace muse38kn_rounds;
    if (!request || tokens.size() > size_t(muse38kn_rounds::max_rows) ||
            !width_ok(int(tokens.size())) || history.size() < tokens.size() + match + muse38kn_rounds::rows) {
        return false;
    }
    const size_t prefix = history.size() - tokens.size();
    session staged{};
    staged.request = request;
    staged.total = int(tokens.size());
    staged.size = prefix > size_t(history_size) ? history_size : int(prefix);
    const auto safe = [&](int32_t id) {
        return id >= 0 && id < vocabulary && allowed(id);
    };
    for (int i = 0; i < staged.total; ++i) {
        const int32_t id = tokens[i].id;
        if (!safe(id) || history[prefix + i] != id) return false;
        staged.inputs[i] = id;
    }
    for (int i = 0; i < staged.size; ++i) {
        const int32_t id = history[prefix - staged.size + i];
        staged.history[i] = safe(id) ? id : -1;
    }
    plan = staged;
    return true;
}

// A receipt never authorizes output. It describes the token rows the GPU
// actually evaluated. The sampler still checks each one against target logits.
inline bool valid_replacements(const muse38kn_rounds::session & plan,
                               const muse38kn_rounds::receipt & actual, int evaluated) {
    namespace r = muse38kn_rounds;
    static_assert(r::rows == rows && r::max_rows == max_rows);
    if (!plan.request || actual.request != plan.request || !width_ok(plan.total) ||
            plan.size < r::match + rows || plan.size > r::history_size ||
            evaluated < rows || evaluated > plan.total || evaluated % rows) return false;
    const uint32_t allowed = ((1u << (evaluated / rows)) - 1u) & ~1u;
    if (actual.changed & ~allowed) return false;
    for (int offset = 0; offset < plan.total; offset += rows) {
        const int stage = offset / rows;
        const bool replaced = (actual.changed & (1u << stage)) != 0;
        const int at = actual.source[stage];
        if (replaced) {
            if (at < r::match || at > plan.size - rows || actual.inputs[offset] == plan.inputs[offset]) return false;
            for (int i = 1; i <= r::match; ++i) {
                if (actual.inputs[offset - i] != plan.history[at - i]) return false;
            }
        }
        for (int i = 0; i < rows; ++i) {
            const int32_t id = actual.inputs[offset + i];
            const int32_t expected = replaced ? plan.history[at + i] : plan.inputs[offset + i];
            if (id < 0 || id >= r::vocabulary || id != expected) return false;
        }
    }
    return true;
}

template<class Proposal, class Input, class Publish>
inline bool apply_replacements(const muse38kn_rounds::session & plan,
                               const muse38kn_rounds::receipt & actual, int evaluated,
                               Proposal & draft, Input & tokens, const Publish & publish) {
    if (!valid_replacements(plan, actual, evaluated) || tokens.size() != size_t(plan.total) ||
            draft.size() != size_t(plan.total - 1)) return false;
    // Check before mutation, including the anchor and all reserved rollback rows.
    for (int i = 0; i < plan.total; ++i) {
        if (tokens[i].id != plan.inputs[i] || (i && draft[i - 1] != plan.inputs[i])) return false;
    }
    if (!publish()) return false;
    for (int i = rows; i < evaluated; ++i) {
        draft[i - 1] = actual.inputs[i];
        tokens[i].id = actual.inputs[i];
    }
    return true;
}

class scope {
    llama_context * owner = nullptr;
public:
    explicit scope(llama_context * ctx, const muse38kn_rounds::session * history = nullptr) {
        if (ctx && muse_38kn_burst_scope(ctx, history)) owner = ctx;
    }
    ~scope() { if (owner) muse_38kn_burst_scope(nullptr, nullptr); }
    bool read_rounds(muse38kn_rounds::receipt & out) const {
        return owner && muse_38kn_burst_receipt(owner, &out);
    }
    bool relabel(const muse38kn_rounds::receipt & out, llama_pos first, int count) const {
        return owner && muse_38kn_burst_relabel(owner, &out, first, count);
    }
    scope(const scope &) = delete;
    scope & operator=(const scope &) = delete;

    int verified_rows(int proposed) const {
        return checked_receipt(proposed, owner ? muse_38kn_burst_rows(owner) : 0);
    }
};
} // namespace muse38kn_burst
