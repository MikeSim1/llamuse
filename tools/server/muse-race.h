#pragma once
#include "muse-next-state.h"
#include "muse-38e-policy.h"
#include "muse-38e-block.h"
#include "llama.h"
#include <algorithm>
#include <random>
#include <cmath>
#include <limits>
#include <vector>
#include "sampling.h"
#include <array>
#include <cstdint>

// Fixed randomness for Muse DFlash2. Each generated position has a separate
// exponential race. Rollback consumes no randomness. Tokens with identical ID
// share their draw between the selector, every path, and the target.
struct muse_race {
    uint64_t key = 0;
    bool active = false;

    static uint64_t mix(uint64_t v) {
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        return v ^ (v >> 31);
    }
    mutable muse_next::request_owner muse_next_owner;
    muse38e::suffix history;
    mutable muse38e::metrics stats;
    bool indexed = false;
    void start_history(const llama_tokens & prompt) {
        indexed = muse38e::options().graft;
        if (indexed) history.reset(prompt.data(), prompt.size());
    }
    void append(llama_token token) {
        if (indexed) history.append(token);
    }
    void reset(uint32_t seed, bool ok) {
        muse_next_owner.reset();
        if (ok && seed == LLAMA_DEFAULT_SEED) seed = std::random_device{}();
        key = mix(seed + 0x9e3779b97f4a7c15ULL);
        active = ok;
    }
    double draw(int pos, llama_token id) const {
        const uint64_t counter = (uint64_t(uint32_t(pos)) << 32) | uint32_t(id);
        const uint64_t bits = mix(counter + key);
        const double u = ((bits >> 12) + 0.5) * 0x1p-52;
        return -std::log(u);
    }
    // A disjoint counter outside the vocabulary selects a joint exit.
    double uniform(int pos) const {
        const uint64_t bits = mix(((uint64_t(uint32_t(pos)) << 32) | 0xffffffffULL) + key);
        return ((bits >> 12) + 0.5) * 0x1p-52;
    }
    bool conditional(common_sampler * smpl, int pos, llama_token fallback, muse38e::distribution & law) const {
        const auto * dist = common_sampler_get_candidates(smpl, false);
        return law.set(dist->data, dist->size, fallback, muse38e::options().rho,
                [&](llama_token id) { return draw(pos, id); });
    }
    // The ordinary sampler has already applied all transforms including
    // the reasoning budget. Use its final distribution for this position.
    llama_token target(common_sampler * smpl, int pos, llama_token fallback) const {
        // Non-tree steps use the same conditional law even at a trimmed tail.
        if (muse38e::options().block) {
            muse38e::distribution law;
            if (conditional(smpl, pos, fallback, law)) return law.pick(uniform(pos));
        }
        const auto * dist = common_sampler_get_candidates(smpl,false);
        double best = std::numeric_limits<double>::infinity();
        llama_token winner = LLAMA_TOKEN_NULL;
        for (size_t i = 0; i < dist->size; ++i) {
            const auto & tok = dist->data[i];
            if (!(tok.p > 0)) continue;
            const double score = draw(pos, tok.id) / tok.p;
            if (score < best || (score == best && tok.id < winner)) {
                best = score;
                winner = tok.id;
            }
        }
        if (winner == LLAMA_TOKEN_NULL) return fallback;
        return winner;
    }
    std::vector<llama_token> verify(common_sampler * smpl, llama_context * ctx, int pos,
                                    const std::vector<int> & indices, const llama_tokens & path) const {
        GGML_ASSERT(indices.size() == path.size()+1);
        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        std::vector<llama_token> tokens;
        tokens.reserve(indices.size());
        for (size_t j = 0; j < indices.size(); ++j) {
            const auto fallback = common_sampler_sample(smpl,ctx,indices[j]);
            const auto id = target(smpl,pos+(int)j,fallback);
            common_sampler_accept(smpl,id,true);
            tokens.push_back(id);
            if (j >= path.size() || path[j] != id || llama_vocab_is_eog(vocab,id)) break;
        }
        return tokens;
    }
};
