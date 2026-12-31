#pragma once
#include <cstdint>

// A regular GGML graph input. Replaying the graph must never reuse a
// previous request's random key, position or enabled state.
struct muse_scout_draw {
    uint64_t key=0;
    int32_t position=0;
    float weight=0;
    float cutoff=0;
    float cap=0;
    float falloff=0;
    int32_t reserved=0;
};
static_assert(sizeof(muse_scout_draw)==32,"DFlash input size");
