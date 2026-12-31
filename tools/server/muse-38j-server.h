#pragma once

#include "ggml-backend.h"
#include "llama.h"
#include "muse-38g.h"
#include "muse-38j-pool.h"
#include <cstdint>

extern "C" LLAMA_API void muse_38j_set_selector(llama_context *, bool);
extern "C" LLAMA_API void muse_38j_lattice_scope(llama_context *);

namespace muse38j_server {

struct controls {
    const bool active   = muse38g::flag_one("MUSE_38J") && muse38g::flag_one("MUSE_38I");
    const bool validate = active && muse38g::flag_one("MUSE_38J_VALIDATE");
    const bool pool     = active && muse38g::flag_one("MUSE_38J_POOL");
    const bool second   = active && muse38g::flag_one("MUSE_38J_SECOND");
    const bool budget   = active && muse38g::flag_one("MUSE_38J_BUDGET");
    const bool fork     = active && muse38g::flag_one("MUSE_38J_FORK");
    const bool recycle  = active && muse38g::flag_one("MUSE_38J_RECYCLE");
    const bool gpu      = active && muse38g::flag_one("MUSE_38J_GPU");
    const bool refresh  = active && muse38g::flag_one("MUSE_38J_REFRESH");
    const bool tree     = pool || second || budget || fork || recycle || gpu;
};

inline const controls & options() {
    static const controls flags;
    return flags;
}

struct selector_scope {
    explicit selector_scope(llama_context * draft, bool enable_pool = true) :
            active(draft != nullptr), pool(active && enable_pool && options().pool) {
        if (active && options().gpu) muse_38j_lattice_scope(draft);
        if (pool) muse_38j_set_selector(draft, true);
    }
    ~selector_scope() {
        if (pool) muse_38j_set_selector(nullptr, false);
        if (active && options().gpu) muse_38j_lattice_scope(nullptr);
    }
    selector_scope(const selector_scope &) = delete;
    selector_scope & operator=(const selector_scope &) = delete;
private:
    bool active;
    bool pool;
};

// Observe only the committed anchor. No speculative descendant may update the
// evidence for a later round. Failed decodes, including throws, discard the
// pending observation before the enclosing attention phase is cleared.
struct refresh_scope {
    using callback = void (*)(int, int32_t);
    static callback resolve() {
        if (!options().refresh) return nullptr;
        const auto cuda = ggml_backend_reg_by_name("CUDA");
        return cuda ? reinterpret_cast<callback>(
            ggml_backend_reg_get_proc_address(cuda, "dense_attention_verify_v1")) : nullptr;
    }
    explicit refresh_scope(bool decoding, int32_t anchor_end) {
        static const auto backend = resolve();
        if (backend && decoding) {
            notify = backend;
            notify(anchor_end > 0 ? 1 : 0, anchor_end);
        }
    }
    void complete(bool success) {
        if (notify) {
            notify(success ? 2 : 3, 0);
            notify = nullptr;
        }
    }
    ~refresh_scope() { complete(false); }
    refresh_scope(const refresh_scope &) = delete;
    refresh_scope & operator=(const refresh_scope &) = delete;
private:
    callback notify = nullptr;
};

} // namespace muse38j_server
