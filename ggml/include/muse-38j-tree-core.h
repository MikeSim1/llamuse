#pragma once

#include "ggml-muse-38j.h"
#include "muse-38j-fork-score.h"
#include "muse-38j-pool.h"
#include "muse-38j-tree-score.h"

namespace muse38j_tree {

constexpr int max_rows = GGML_MUSE_38J_TREE_ROWS;
constexpr int capacity = (max_rows - 1) *
        (muse38j_tree_score::max_candidates + GGML_MUSE_38J_RECYCLE_CHOICES + 1);

struct settings {
    int lattice_rows;
    int rows;
    int anchor;
    int vocabulary;
    int leaf_cap;
    int eog_count;
    int eog[GGML_MUSE_38J_MAX_EOG];
    int second_count;
    int second[max_rows - 1];
    muse38j::fork_profile fork;
    int recycle_count;
    ggml_muse_38j_recycle_entry recycle[GGML_MUSE_38J_MAX_RECYCLE];
};

struct option {
    double mass;
    int parent;
    int pred;
    int token;
    int divergence;
};

struct scratch {
    option options[capacity];
    int children[max_rows];
    int divergence[max_rows];
    int count;
};

MUSE_38J_TREE_HD inline bool valid(const settings & input) {
    if ((input.lattice_rows != 8 && input.lattice_rows != 16) ||
        (input.rows != 8 && input.rows != 16) || input.rows > input.lattice_rows ||
        input.anchor < 0 || input.anchor >= input.vocabulary ||
        input.leaf_cap < 1 || input.leaf_cap > input.rows / 2 ||
        input.eog_count < 0 || input.eog_count > GGML_MUSE_38J_MAX_EOG ||
        input.recycle_count < 0 || input.recycle_count > GGML_MUSE_38J_MAX_RECYCLE ||
        input.second_count < 0 || input.second_count >= max_rows) return false;
    for (int i = 0; i < input.second_count; ++i) {
        if (input.second[i] < 0 || input.second[i] >= input.vocabulary) return false;
    }
    for (int i = 0; i < input.recycle_count; ++i) {
        if (input.recycle[i].count < 0 || input.recycle[i].count > GGML_MUSE_38J_RECYCLE_CHOICES) return false;
    }
    return true;
}

MUSE_38J_TREE_HD inline bool eligible(const settings & input, int token) {
    for (int i = 0; i < input.eog_count; ++i) {
        if (token == input.eog[i]) return false;
    }
    return true;
}

MUSE_38J_TREE_HD inline void begin(const settings & input, ggml_muse_38j_tree_result & out, scratch & work) {
    out = {};
    out.shape_index = -1;
    out.parent[0] = -1;
    out.token[0] = input.anchor;
    out.score[0] = 1;
    out.leaves = 1;
    work.count = 0;
    for (int i = 0; i < max_rows; ++i) {
        work.children[i] = 0;
        work.divergence[i] = 0;
    }
}

MUSE_38J_TREE_HD inline int layout_width(const float * lattice, int width) {
    return width > muse38j_pool::marker_offset &&
        lattice[muse38j_pool::marker_offset] == muse38j_pool::active_marker ? width : muse38j_pool::narrow_values;
}

MUSE_38J_TREE_HD inline bool valid_row(const settings & input, const float * lattice, int pitch, int width, int depth) {
    const auto row = muse38j_pool::read_row(lattice + depth * pitch, width);
    if (depth > 1 && row.predecessors != muse38j_pool::read_row(lattice + (depth - 1) * pitch, width).width) {
        return false;
    }
    for (int j = 0; j < row.width; ++j) {
        const float id = row.ids[j];
        if (!(id >= 0.f && id < input.vocabulary) || id != float(int(id))) return false;
        for (int i = 0; i < j; ++i) {
            if (row.ids[i] == id) return false;
        }
    }
    return true;
}

MUSE_38J_TREE_HD inline void boost(scratch & work, const muse38j_pool::row_layout & row,
        int start, int parent, int token, double prior) {
    for (int j = start; j < work.count; ++j) {
        if (work.options[j].token == token) {
            work.options[j].mass += prior;
            return;
        }
    }
    int pred = 0;
    while (pred < row.width && row.ids[pred] != float(token)) ++pred;
    work.options[work.count++] = {prior, parent, pred == row.width ? -1 : pred, token, 0};
}

MUSE_38J_TREE_HD inline bool admissible(const settings & input, int token, double prior) {
    return token >= 0 && token < input.vocabulary && prior > 0 && prior < 1 && eligible(input, token);
}

MUSE_38J_TREE_HD inline bool better(const scratch & work, int next, int current) {
    if (next < 0) return false;
    if (current < 0) return true;
    const auto & a = work.options[next];
    const auto & b = work.options[current];
    if (a.mass != b.mass) return a.mass > b.mass;
    if (a.token != b.token) return a.token < b.token;
    return a.parent < b.parent;
}

MUSE_38J_TREE_HD inline bool expand(const settings & input, const float * lattice, int pitch, int width, int parent,
        const ggml_muse_38j_tree_result & out, scratch & work, int * best = nullptr) {
    if (best) *best = -1;
    const int d = out.depth[parent] + 1;
    if (d >= input.lattice_rows) return true;
    const auto row = muse38j_pool::read_row(lattice + d * pitch, width);
    const int start = work.count;
    const int predecessor = out.pred[parent];
    if (predecessor >= row.predecessors) return false;

    int32_t path[max_rows];
    for (int p = parent; p >= 0; p = out.parent[p]) path[out.depth[p]] = out.token[p];
    int primary = -1;
    if (predecessor >= 0) {
        double values[muse38j_tree_score::max_candidates];
        const float * logits = row.scores + row.width * predecessor;
        double sum = muse38j_tree_score::estimate(logits, row.width, d, values);
        if (!(sum > 0)) return false;
        primary = 0;
        for (int j = 1; j < row.width; ++j) {
            if (logits[j] > logits[primary]) primary = j;
        }
        if (input.fork.size > 0 && work.divergence[parent]) {
            for (int j = 0; j < row.width; ++j) {
                const double multiplier = muse38j::fork_multiplier(input.fork, path, d,
                    work.divergence[parent], int(row.ids[j]));
                sum += values[j] * (multiplier - 1);
                values[j] *= multiplier;
            }
        }
        for (int j = 0; j < row.width; ++j) {
            const int token = int(row.ids[j]);
            if (eligible(input, token)) {
                work.options[work.count++] = {values[j] / sum, parent, j, token, 0};
            }
        }
    }

    for (int i = 0; i < input.recycle_count; ++i) {
        const auto & entry = input.recycle[i];
        if (entry.predecessor != out.token[parent]) continue;
        double sum = 0;
        for (int j = 0; j < entry.count; ++j) {
            if (admissible(input, entry.token[j], entry.prior[j])) sum += entry.prior[j];
        }
        if (sum > 0 && sum < 1) {
            for (int j = start; j < work.count; ++j) work.options[j].mass *= 1 - sum;
            for (int j = 0; j < entry.count; ++j) {
                if (admissible(input, entry.token[j], entry.prior[j])) {
                    boost(work, row, start, parent, entry.token[j], entry.prior[j]);
                }
            }
        }
        break;
    }

    if (d <= input.second_count) {
        bool matches = true;
        for (int j = 1; j < d; ++j) matches = matches && path[j] == input.second[j - 1];
        const int alternative = input.second[d - 1];
        if (matches && eligible(input, alternative)) {
            constexpr double prior = .125;
            for (int j = start; j < work.count; ++j) work.options[j].mass *= 1 - prior;
            boost(work, row, start, parent, alternative, prior);
        }
    }

    for (int j = start; j < work.count; ++j) {
        auto & option = work.options[j];
        option.mass *= out.score[parent];
        option.divergence = (primary < 0 || option.pred != primary) ? d : work.divergence[parent];
        if (best && option.mass > 0 && better(work, j, *best)) *best = j;
    }
    return true;
}

MUSE_38J_TREE_HD inline bool selectable(int leaf_cap, const ggml_muse_38j_tree_result & out,
        const scratch & work, int candidate) {
    const auto & edge = work.options[candidate];
    return edge.mass > 0 && (out.leaves < leaf_cap || work.children[edge.parent] == 0);
}

MUSE_38J_TREE_HD inline void select(ggml_muse_38j_tree_result & out, scratch & work, int r, int winner) {
    auto & edge = work.options[winner];
    const int p = edge.parent;
    out.parent[r] = p;
    out.pred[r] = edge.pred;
    out.token[r] = edge.token;
    out.depth[r] = out.depth[p] + 1;
    out.score[r] = edge.mass;
    out.leaves += work.children[p]++ != 0;
    out.deepest = out.deepest > out.depth[r] ? out.deepest : out.depth[r];
    work.divergence[r] = edge.divergence;
    edge.mass = 0;
}


MUSE_38J_TREE_HD inline double rate(const ggml_muse_38j_tree_shape & shape, const ggml_muse_38j_tree_result & tree) {
    if (!(shape.verifier_us > 0)) return 0;
    double expected = 0;
    for (int i = 0; i < tree.rows; ++i) expected += tree.score[i];
    return muse38j_tree_score::min(tree.deepest + 1,
        muse38j_tree_score::max(1, expected + shape.correction)) / shape.verifier_us;
}

inline bool build(const settings & input, const float * lattice, int stride,
        ggml_muse_38j_tree_result & out, scratch & work, int plane_width = 0) {
    if (!valid(input) || !lattice || stride < muse38j_pool::narrow_values ||
        (plane_width && (plane_width < muse38j_pool::narrow_values || plane_width > stride))) return false;
    const int width = layout_width(lattice, plane_width ? plane_width : stride);
    for (int depth = 1; depth < input.lattice_rows; ++depth) {
        if (!valid_row(input, lattice, stride, width, depth)) return false;
    }
    begin(input, out, work);
    for (int r = 1; r < input.rows; ++r) {
        if (!expand(input, lattice, stride, width, r - 1, out, work)) return false;
        int best = -1;
        for (int j = 0; j < work.count; ++j) {
            if (selectable(input.leaf_cap, out, work, j) && better(work, j, best)) best = j;
        }
        if (best < 0) return false;
        select(out, work, r, best);
    }
    out.rows = input.rows;
    return true;
}

} // namespace muse38j_tree
