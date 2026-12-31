#pragma once

#include "../../common/muse-38kn-sampling.h"
#include "../../ggml/src/muse-38kn.h"
#include "ggml-backend.h"
#include "llama.h"
#include <utility>

namespace muse38kn_sampling {

class request {
    uint64_t ticket = 0;
    get_fn reader = nullptr;
    const common_sampler * owner = nullptr;
    int32_t position = -1;

public:
    struct guard {
        uint64_t ticket = 0;
        end_fn end = nullptr;
        guard() = default;
        guard(uint64_t ticket, end_fn end) : ticket(ticket), end(end) {}
        guard(const guard &) = delete;
        guard(guard && other) noexcept : ticket(std::exchange(other.ticket, 0)), end(other.end) {}
        guard & operator=(const guard &) = delete;
        ~guard() {
            if (ticket) end(ticket);
        }
    };

    guard arm(llama_context * ctx, common_sampler * sampler, int32_t pos, bool race, uint64_t key,
              int width = 1, const int32_t * parent = nullptr, const int32_t * token = nullptr, int feature = 20) {
        clear();
        if (!muse38kn::enabled(feature) || !ctx || !sampler ||
                width < 1 || width > max_rows || (width > 1 && (!race || !parent || !token))) return {};

        plan proposed{};
        proposed.width = width;
        proposed.feature = feature;
        proposed.parent[0] = -1;
        proposed.pos = pos;
        proposed.race = race;
        proposed.key = key;
        for (int i = 1; i < width; ++i) {
            if (parent[i] < 0 || parent[i] >= i) return {};
            proposed.parent[i] = parent[i];
            proposed.depth[i] = proposed.depth[parent[i]] + 1;
            proposed.token[i] = token[i];
        }
        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        if (!configure(sampler, vocab, proposed)) return {};

        auto reg = ggml_backend_reg_by_name("CUDA");
        if (!reg) return {};
        auto begin = reinterpret_cast<begin_fn>(ggml_backend_reg_get_proc_address(reg, "muse38kn_sample_begin_v1"));
        auto end = reinterpret_cast<end_fn>(ggml_backend_reg_get_proc_address(reg, "muse38kn_sample_end_v1"));
        auto get = reinterpret_cast<get_fn>(ggml_backend_reg_get_proc_address(reg, "muse38kn_sample_get_v1"));
        if (!begin || !end || !get) return {};
        reader = get;
        ticket = begin(ctx, &proposed);
        owner = sampler;
        position = pos;
        return guard(ticket, end);
    }

    void clear() {
        ticket = 0;
        reader = nullptr;
        owner = nullptr;
        position = -1;
    }

    bool read(const common_sampler * sampler, int32_t pos, receipt & result) {
        const auto id = ticket;
        ticket = 0;
        return id && sampler == owner && pos == position && reader && reader(id, &result);
    }
};

} // namespace muse38kn_sampling
