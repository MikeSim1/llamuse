#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

struct muse_group_paths {
    static constexpr int max_rows = 16;
    static constexpr int max_groups = 8;

    int count = 0;
    int query_group[max_rows] = {};
    // Physical row index at each canonical depth, with the remaining
    // temporary rows making it a permutation of the ordinary batch slots.
    int maps[max_groups][max_rows] = {};

    explicit operator bool() const { return count > 0; }
};

static inline muse_group_paths muse_plan_group_paths(const int * parent, int n) {
    if (!parent || (n != 8 && n != 16) || parent[0] != -1) {
        return {};
    }

    int depth[muse_group_paths::max_rows] = {};
    bool has_child[muse_group_paths::max_rows] = {};
    for (int i = 1; i < n; ++i) {
        if (parent[i] < 0 || parent[i] >= i) {
            return {};
        }
        has_child[parent[i]] = true;
        depth[i] = depth[parent[i]] + 1;
    }

    std::array<int, muse_group_paths::max_groups> leaves;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (!has_child[i]) {
            if (count == n/2) {
                return {};
            }
            leaves[count++] = i;
        }
    }
    std::stable_sort(leaves.begin(), leaves.begin() + count, [&](int a, int b) { return depth[a] > depth[b]; });

    muse_group_paths plan;
    plan.count = count;
    std::fill_n(plan.query_group, n, -1);
    for (int group = 0; group < n/2; ++group) {
        if (group >= count) {
            for (int i = 0; i < n; ++i) {
                plan.maps[group][i] = i;
            }
            continue;
        }

        bool used[muse_group_paths::max_rows] = {};
        const int leaf = leaves[group];
        for (int i = leaf; i >= 0; i = parent[i]) {
            plan.maps[group][depth[i]] = i;
            used[i] = true;
            if (plan.query_group[i] < 0) {
                plan.query_group[i] = group;
            }
        }
        int next = 0;
        for (int i = depth[leaf] + 1; i < n; ++i) {
            while (used[next]) {
                ++next;
            }
            plan.maps[group][i] = next++;
        }
    }
    return plan;
}
