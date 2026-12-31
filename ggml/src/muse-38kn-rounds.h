#pragma once
#include <cstdint>

// A bounded greedy chain can choose a new proposal only after a complete
// eight-row forward has verified its seven candidates and emitted a bonus.
namespace muse38kn_rounds {
constexpr int rows = 8;
constexpr int max_rows = 64;
constexpr int stages = max_rows / rows;
constexpr int width = 6656;
constexpr int capacity = 256;
constexpr int history_size = 512;
constexpr int vocabulary = 202048;
constexpr int match = 3;

struct session {
    uint64_t request;              // Nonzero owner, never reused for another request
    int total;                     // 16, 32 or 64 target rows
    int size;                      // Number of available historical ids
    int32_t history[history_size]; // -1 separates ordinary text segments
    int32_t inputs[max_rows];      // Original host inputs, including the first anchor
};

struct receipt {
    uint64_t request;              // Must match the active request on return
    uint32_t changed;              // 1u << (offset / rows), bit zero always clear
    int32_t source[stages];        // History index of each selected bonus
    int32_t inputs[max_rows];      // Original ids with submitted replacements applied
};

struct table {
    session plan;
    receipt result;
    int32_t tags[capacity];
    float embedding[capacity][width];
};

using read = bool (*)(receipt *);
inline constexpr const char * symbol = "muse_38kn_rounds_read_v1";
} // namespace muse38kn_rounds
