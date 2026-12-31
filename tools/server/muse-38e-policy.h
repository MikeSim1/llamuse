#pragma once

#include "muse-38e-suffix.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace muse38e {

struct config {
    static bool flag(const char * name) {
        const char * val = std::getenv(name);
        return val && !std::strcmp(val, "1");
    }
    static double number(const char * name, double def, double low, double high) {
        const char * val = std::getenv(name);
        if (!val || !*val) return def;
        char * tail = nullptr;
        const double parsed = std::strtod(val, &tail);
        return !*tail && parsed >= low && parsed <= high ? parsed : def;
    }
    bool diagnostics = flag("MUSE_38E_DIAGNOSTICS");
    bool dynamic = flag("MUSE_38E_TREE");
    bool graft = flag("MUSE_38E_SUFFIX");
    bool block = flag("MUSE_38E_BLOCK");
    bool select = flag("MUSE_38E_SELECTOR");
    bool conditioned = flag("MUSE_38E_POOL");
    int keep = int(number("MUSE_38E_KEEP", 10, 1, 15));
    double rho = number("MUSE_38E_SHARED", .99, 0, 1);
    double graft_weight = number("MUSE_38E_GRAFT_WEIGHT", .55, 0, 1);
    double depth_scale = number("MUSE_38E_DEPTH_SCALE", 1.04, .5, 1.8);
    int width = int(number("MUSE_38E_WIDTH", 0, 0, 15));
};

inline const config & options() {
    static const config value{};
    return value;
}

struct metrics {
    int rounds = 0, wide = 0, rows = 0, commits = 0, leaves = 0;
    int dynamic = 0, blocks = 0, evaluated = 0, alternatives = 0;
    int pooled = 0, recovered = 0, selected_late = 0;
    int matched = 0, injected = 0, grafted = 0, successful = 0, unique_success = 0;
    int eos = 0, limit = 0, absent = 0, pruned = 0, frontier = 0;
    int first[16] = {}, missing[16] = {}, cut[16] = {};

    void print() const {
        if (!options().diagnostics || !rounds) return;
        // No prompt data, generated text, token IDs or request keys.
        std::fprintf(stderr,
                "Muse 38e rounds=%d wide=%d rows=%d commits=%d leaves=%d dynamic=%d blocks=%d evaluated=%d alternatives=%d "
                "pooled=%d recovered=%d selected_late=%d matched=%d injected=%d grafted=%d successful=%d unique_success=%d eos=%d limit=%d absent=%d pruned=%d frontier=%d",
                rounds, wide, rows, commits, leaves, dynamic, blocks, evaluated, alternatives, pooled, recovered, selected_late, matched, injected, grafted,
                successful, unique_success, eos, limit, absent, pruned, frontier);
        for (int i = 0; i < 16; ++i) {
            if (first[i]) std::fprintf(stderr, " d%d=%d/%d/%d", i+1, first[i], missing[i], cut[i]);
        }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
};

inline int leaf_cap(int rows, double confidence, double runner_up) {
    // Strong continuations favor depth. Allow more siblings for ambiguous starts.
    // The grouped CUDA map reserves rows/2 paths, including copy branches.
    if (confidence >= .94 && runner_up < .035) return std::max(2, rows/4);
    if (confidence >= .78 && runner_up < .13) return std::max(3, rows/2-1);
    return rows/2;
}

// First keep the strongest conditional logits. Reserve the other slots
// for the shared race, with a fresh ordering for each concrete parent.
inline void shortlist(const float * ids, const float * score, const double * noise,
                      double inv_t, int keep, int * chosen) {
    int order[64];
    for (int j=0; j<64; ++j) order[j]=j;
    auto higher=[&](int a,int b) {
        return score[a]>score[b] || (score[a]==score[b] && ids[a]<ids[b]);
    };
    std::partial_sort(order,order+keep,order+64,higher);
    double priority[64];
    for (int j=keep; j<64; ++j) {
        const int id=order[j];
        priority[id]=score[id]*inv_t-std::log(noise[id]);
    }
    std::partial_sort(order+keep,order+16,order+64,[&](int a, int b) {
        return priority[a]>priority[b] || (priority[a]==priority[b] && ids[a]<ids[b]);
    });
    std::copy_n(order,16,chosen);
}
} // namespace muse38e
