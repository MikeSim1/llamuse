#pragma once

#include <vector>

namespace muse38kn_graph {

constexpr int max_nodes = 384;
constexpr int min_launches = 4;
constexpr int max_kv_rows = 8192;

constexpr bool verify_width(int rows) {
    return rows == 8 || rows == 16;
}

enum class op {
    eager,
    passive,
    compute,
    attention,
    terminal,
};

struct range {
    int end = 0;
    bool attention = false;
};

// Map the first node of each segment to its exclusive end. An eager node
// starts a new segment; logits and sampling terminate segment planning.
template<typename Classify>
std::vector<range> plan(int nodes, Classify classify) {
    if (nodes <= 0) return {};
    std::vector<range> result(nodes);
    int first = 0;
    int launches = 0;
    bool attention = false;
    for (int i = 0; i < nodes; ++i) {
        const op kind = classify(i);
        if (kind == op::eager || kind == op::terminal || i - first == max_nodes) {
            if (launches >= min_launches) {
                result[first] = {i, attention};
            }
            first = i;
            launches = 0;
            attention = false;
        }
        if (kind == op::terminal) break;
        if (kind == op::eager) {
            first = i + 1;
        } else if (kind == op::compute || kind == op::attention) {
            ++launches;
            attention |= kind == op::attention;
        }
    }
    return result;
}

} // namespace muse38kn_graph
