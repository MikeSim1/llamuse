#pragma once

#include "ggml-backend.h"
#include "muse-38j-fork.h"
#include "muse-38j-pool.h"
#include "muse-38j-tree-score.h"
#include <iterator>
#include <numeric>

namespace muse38j {

inline bool tree_result_valid(const ggml_muse_38j_tree_result & result, tree_shape shape, int lattice_rows,
                              llama_token anchor, const llama_vocab * vocab) {
    if (result.rows != shape.rows || result.parent[0] != -1 || result.depth[0] != 0 ||
            result.token[0] != anchor || result.pred[0] != 0 || result.score[0] != 1.) return false;
    const int vocabulary = llama_vocab_n_tokens(vocab);
    bool has_child[GGML_MUSE_38J_TREE_ROWS] = {};
    int leaves = 1;
    int deepest = 0;
    for (int row = 1; row < result.rows; ++row) {
        const int parent = result.parent[row];
        const auto token = result.token[row];
        if (parent < 0 || parent >= row || result.depth[row] != result.depth[parent] + 1 ||
                result.depth[row] >= lattice_rows || token < 0 || token >= vocabulary ||
                llama_vocab_is_eog(vocab, token) || result.pred[row] < -1 || result.pred[row] >= muse38j_pool::wide_width ||
                !std::isfinite(result.score[row]) || !(result.score[row] > 0.) ||
                result.score[row] > result.score[parent] * (1. + 1.e-12)) return false;
        for (int sibling = parent + 1; sibling < row; ++sibling) {
            if (result.parent[sibling] == parent && result.token[sibling] == token) return false;
        }
        leaves += has_child[parent];
        has_child[parent] = true;
        deepest = std::max(deepest, result.depth[row]);
    }
    return leaves == result.leaves && deepest == result.deepest && leaves <= shape.leaf_cap;
}

inline bool tree_results_match(const ggml_muse_38j_tree_result & lhs, const ggml_muse_38j_tree_result & rhs) {
    if (lhs.rows != rhs.rows || lhs.leaves != rhs.leaves || lhs.deepest != rhs.deepest) return false;
    for (int row = 0; row < lhs.rows; ++row) {
        if (lhs.parent[row] != rhs.parent[row] || lhs.depth[row] != rhs.depth[row] || lhs.pred[row] != rhs.pred[row] ||
                lhs.token[row] != rhs.token[row] || std::abs(lhs.score[row] - rhs.score[row]) > 1.e-9) return false;
    }
    return true;
}

inline int tree_eog(const llama_vocab * vocab, int32_t * ids) {
    // The server owns one model vocabulary. Once cached, preparation is
    // constant in vocabulary size and unsupported vocabularies use the CPU.
    struct eog_cache {
        const llama_vocab * vocab = nullptr;
        int count = 0;
        int32_t ids[GGML_MUSE_38J_MAX_EOG] = {};
    };
    static thread_local eog_cache cached;
    if (cached.vocab != vocab) {
        cached.vocab = vocab;
        cached.count = 0;
        for (int id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
            if (!llama_vocab_is_eog(vocab, id)) continue;
            if (cached.count == GGML_MUSE_38J_MAX_EOG) {
                cached.count = -1;
                break;
            }
            cached.ids[cached.count++] = id;
        }
    }
    if (cached.count >= 0) std::copy_n(cached.ids, cached.count, ids);
    return cached.count;
}

} // namespace muse38j

inline bool muse_branch_plan::build_38j(const float * lattice, int stride, int n, int pos, const muse_race & random,
                                       const llama_vocab * vocab, llama_token anchor, const muse38j::tree_round & round) {
    constexpr int max_candidates = muse38j_tree_score::max_candidates;
    constexpr int max_tree_rows = GGML_MUSE_38J_TREE_ROWS;
    if ((n != 8 && n != 16) || !vocab || !lattice || stride < k * (k + 1) ||
            anchor < 0 || anchor >= llama_vocab_n_tokens(vocab)) return false;

    const auto & cfg = muse38e::options();
    const auto * recycle = round.recycle && !round.recycle->empty() ? round.recycle : nullptr;
    auto * history = random.muse_next_owner.ptr.get();
    const int history_limit = history ? history->begin(pos, anchor, n, false) : n / 2;
    const int default_shape = n == 16 ? 2 : 0;
    const bool adaptive = muse38j::tree_budget_enabled() && round.budget && !history &&
                          (round.remaining < 0 || round.remaining >= n);
    const int region = muse38j::tree_budget::region(round.context_tokens, round.reasoning);
    const int probe = adaptive ? round.budget->probe(region, n) : default_shape;
    const bool validate = muse38j::tree_validate_enabled();
    const bool trace = muse38j::tree_trace_enabled();
    const int vocabulary = llama_vocab_n_tokens(vocab);
    muse38j::fork_profile profile{};
    if (round.fork) round.fork->prepare(pos, anchor, profile);

    int second_count = 0;
    int32_t second[max_tree_rows - 1] = {};
    if (round.second) {
        for (llama_token id : *round.second) {
            if (second_count >= n - 1 || id < 0 || id >= vocabulary || llama_vocab_is_eog(vocab, id)) break;
            second[second_count++] = id;
        }
    }

    struct row_info {
        muse38j_pool::row_layout packed{};
        bool eog[max_candidates] = {};
    } lattice_rows[max_tree_rows];
    struct estimate {
        double total;
        double mass[max_candidates];
        int primary;
    } estimates[muse38j::tree_shapes.size() * (max_tree_rows - 1)];
    int estimate_index[max_tree_rows][max_candidates];
    int estimate_count = 0;
    bool has_wide_row = false;
    bool parsed = false;

    const auto parse_lattice = [&] {
        if (parsed) return true;
        const bool wide = muse38j_pool::enabled() && stride > muse38j_pool::marker_offset &&
                          lattice[muse38j_pool::marker_offset] == muse38j_pool::active_marker;
        for (int depth = 1; depth < n; ++depth) {
            const auto * row = lattice + depth * stride;
            auto & info = lattice_rows[depth];
            info.packed = muse38j_pool::read_row(row, wide ? stride : k * (k + 1));
            if (depth > 1 && info.packed.predecessors != lattice_rows[depth - 1].packed.width) return false;
            has_wide_row |= info.packed.width > k;
            for (int j = 0; j < info.packed.width; ++j) {
                const float id = info.packed.ids[j];
                if (!(id >= 0.f && id < vocabulary) || id != float(llama_token(id))) return false;
                for (int i = 0; i < j; ++i) if (info.packed.ids[i] == id) return false;
                info.eog[j] = llama_vocab_is_eog(vocab, llama_token(id));
            }
            std::fill_n(estimate_index[depth], max_candidates, -1);
        }
        parsed = true;
        return true;
    };

    struct trial {
        ggml_muse_38j_tree_result result{};
        bool graft[max_tree_rows] = {};
        bool wide_pool = false;
        bool gpu = false;
        double expected = 0.;
    };
    const auto cpu_tree = [&](muse38j::tree_shape shape, trial & plan) {
        if (!parse_lattice()) return false;
        plan = {};
        struct edge {
            int parent;
            int predecessor;
            int divergence;
            llama_token token;
            double reach;
            bool graft;
        };
        edge frontier[(max_tree_rows - 1) * (max_candidates + 6)];
        int end = 0;
        int divergence[max_tree_rows] = {};
        bool has_child[max_tree_rows] = {};
        auto & out = plan.result;
        out.rows = shape.rows;
        out.leaves = 1;
        out.parent[0] = -1;
        out.token[0] = anchor;
        out.score[0] = 1.;

        const auto expand = [&](int parent) {
            const int depth = out.depth[parent] + 1;
            if (depth >= n) return true;
            const auto & info = lattice_rows[depth];
            const auto & row = info.packed;
            const int predecessor = out.pred[parent];
            int primary = -1;
            int count = 0;
            edge edges[max_candidates + 6];
            llama_token prefix[max_tree_rows];
            for (int p = parent; p >= 0; p = out.parent[p]) prefix[out.depth[p]] = out.token[p];
            if (predecessor >= 0) {
                if (predecessor >= row.predecessors) return false;
                auto & index = estimate_index[depth][predecessor];
                if (index < 0) {
                    if (estimate_count >= int(std::size(estimates))) return false;
                    index = estimate_count++;
                    auto & law = estimates[index];
                    const float * logits = row.scores + row.width * predecessor;
                    law.total = muse38j_tree_score::estimate(logits, row.width, depth, law.mass);
                    if (!(law.total > 0.)) return false;
                    law.primary = int(std::max_element(logits, logits + row.width) - logits);
                }
                const auto & law = estimates[index];
                if (!(law.total > 0.)) return false;
                double value[max_candidates];
                std::copy_n(law.mass, row.width, value);
                double total = law.total;
                if (history) history->reweight(parent, depth, out.parent, out.token, row.ids, row.width, value, total);
                if (profile.size && divergence[parent]) {
                    for (int j = 0; j < row.width; ++j) {
                        const auto multiplier = muse38j::fork_multiplier(profile, prefix, depth, divergence[parent],
                                                                         llama_token(row.ids[j]));
                        total += value[j] * (multiplier - 1.);
                        value[j] *= multiplier;
                    }
                }
                if (!(total > 0.) || !std::isfinite(total)) return false;
                primary = law.primary;
                for (int j = 0; j < row.width; ++j) {
                    if (!info.eog[j]) edges[count++] = {parent, j, 0, llama_token(row.ids[j]), value[j] / total, false};
                }
            }

            const auto boost = [&](llama_token id, double prior, bool graft) {
                for (int j = 0; j < count; ++j) {
                    if (edges[j].token == id) {
                        edges[j].reach += prior;
                        edges[j].graft |= graft;
                        return;
                    }
                }
                const float * found = std::find(row.ids, row.ids + row.width, float(id));
                const int index = found == row.ids + row.width ? -1 : int(found - row.ids);
                edges[count++] = {parent, index, 0, id, prior, graft};
            };
            if (recycle) {
                if (const auto * entry = recycle->lookup(out.token[parent])) {
                    double sum = 0.;
                    const auto admissible = [&](llama_token id, double prior) {
                        return id >= 0 && id < vocabulary && !llama_vocab_is_eog(vocab, id) && prior > 0. && prior < 1.;
                    };
                    for (int j = 0; j < entry->count; ++j) {
                        const auto & item = entry->alternatives[j];
                        if (admissible(item.id, item.prior)) sum += item.prior;
                    }
                    if (sum > 0. && sum < 1.) {
                        for (int j = 0; j < count; ++j) edges[j].reach *= 1. - sum;
                        for (int j = 0; j < entry->count; ++j) {
                            const auto & item = entry->alternatives[j];
                            if (admissible(item.id, item.prior)) boost(item.id, item.prior, false);
                        }
                    }
                }
            }
            if (depth <= second_count && std::equal(prefix + 1, prefix + depth, second)) {
                constexpr double second_prior = 0.125;
                for (int j = 0; j < count; ++j) edges[j].reach *= 1. - second_prior;
                boost(second[depth - 1], second_prior, false);
            }
            if (random.indexed) {
                llama_token copies[2];
                double confidence[2];
                const int copies_count = random.history.candidates(prefix + 1, depth - 1, copies, confidence, 2);
                for (int j = 0; j < copies_count; ++j) {
                    const auto id = copies[j];
                    const double strength = cfg.graft_weight * confidence[j] * confidence[j];
                    if (id >= 0 && id < vocabulary && !llama_vocab_is_eog(vocab, id) && strength > 0. && strength <= 1.) {
                        for (int z = 0; z < count; ++z) edges[z].reach *= 1. - strength;
                        boost(id, strength, true);
                    }
                }
            }
            for (int j = 0; j < count; ++j) {
                auto & edge = edges[j];
                edge.reach *= out.score[parent];
                edge.divergence = primary < 0 || edge.predecessor != primary ? depth : divergence[parent];
                if (edge.reach > 0.) frontier[end++] = edge;
            }
            return true;
        };

        for (int row = 1; row < shape.rows; ++row) {
            if (!expand(row - 1)) return false;
            int best = -1;
            for (int i = 0; i < end; ++i) {
                const auto & edge = frontier[i];
                if (has_child[edge.parent] && out.leaves >= shape.leaf_cap) continue;
                if (best < 0 || edge.reach > frontier[best].reach || (edge.reach == frontier[best].reach &&
                        (edge.token < frontier[best].token || (edge.token == frontier[best].token &&
                         edge.parent < frontier[best].parent)))) best = i;
            }
            if (best < 0) return false;
            const auto edge = frontier[best];
            frontier[best] = frontier[--end];
            out.leaves += has_child[edge.parent];
            has_child[edge.parent] = true;
            out.parent[row] = edge.parent;
            out.depth[row] = out.depth[edge.parent] + 1;
            out.deepest = std::max(out.deepest, out.depth[row]);
            out.pred[row] = edge.predecessor;
            out.token[row] = edge.token;
            out.score[row] = edge.reach;
            plan.graft[row] = edge.graft;
            divergence[row] = edge.divergence;
        }
        plan.wide_pool = has_wide_row;
        return muse38j::tree_result_valid(out, shape, n, anchor, vocab);
    };

    static const auto gpu_build = []() -> ggml_muse_38j_tree_build_fn {
        if (!muse38j::tree_flag("MUSE_38J_GPU")) return nullptr;
        const auto backend = ggml_backend_reg_by_name("CUDA");
        return backend ? reinterpret_cast<ggml_muse_38j_tree_build_fn>(
                ggml_backend_reg_get_proc_address(backend, "muse_38j_tree_build_v1")) : nullptr;
    }();
    ggml_muse_38j_recycle_entry recycled_edges[GGML_MUSE_38J_MAX_RECYCLE];
    const bool gpu_eligible = gpu_build && !history && !random.indexed;
    const int recycle_count = gpu_eligible && recycle ? recycle->snapshot(recycled_edges, GGML_MUSE_38J_MAX_RECYCLE) : 0;
    const bool try_gpu = gpu_eligible && recycle_count >= 0;
    const auto cpu_one = [&](int shape_index, trial & plan) {
        auto shape = muse38j::tree_shapes[shape_index];
        if (history) shape.leaf_cap = std::clamp(history_limit, 1, shape.leaf_cap);
        if (!cpu_tree(shape, plan)) return false;
        plan.expected = std::accumulate(plan.result.score, plan.result.score + shape.rows, 0.);
        return true;
    };

    const auto choose_cpu = [&](trial & chosen) {
        if (probe >= 0 && cpu_one(probe, chosen)) return probe;
        int chosen_shape = -1;
        double best_rate = -1.;
        for (int shape = 0; shape < int(muse38j::tree_shapes.size()); ++shape) {
            if (muse38j::tree_shapes[shape].rows > n || shape == probe) continue;
            trial candidate;
            if (!cpu_one(shape, candidate)) continue;
            const double rate = adaptive ? round.budget->rate(region, shape, candidate.expected,
                                                             candidate.result.deepest + 1, round.draft_us) : 0.;
            if (rate > best_rate) {
                best_rate = rate;
                chosen = candidate;
                chosen_shape = shape;
            }
        }
        return chosen_shape;
    };

    const auto choose_gpu = [&](trial & chosen) {
        ggml_muse_38j_tree_request request{};
        request.host_lattice = lattice;
        request.draft_context = round.draft_context;
        request.fork_profile = profile.size ? &profile : nullptr;
        request.recycle = recycle_count ? recycled_edges : nullptr;
        request.recycle_count = recycle_count;
        request.row_stride = stride;
        request.lattice_rows = n;
        request.anchor = anchor;
        request.vocabulary = vocabulary;
        request.eog_count = muse38j::tree_eog(vocab, request.eog);
        request.second_count = second_count;
        std::copy_n(second, second_count, request.second);
        if (request.eog_count < 0) return -1;

        if (probe >= 0) {
            request.rows = muse38j::tree_shapes[probe].rows;
            request.leaf_cap = muse38j::tree_shapes[probe].leaf_cap;
        } else {
            for (int index = 0; index < int(muse38j::tree_shapes.size()); ++index) {
                const auto shape = muse38j::tree_shapes[index];
                if (shape.rows > n) break;
                const auto cost = round.budget->coefficients(region, index, round.draft_us);
                request.shape[request.shape_count++] = {shape.rows, shape.leaf_cap, cost.verifier_us, cost.correction};
            }
            // Keep the single-shape fields valid for backends that also check the default shape.
            request.rows = request.shape[0].rows;
            request.leaf_cap = request.shape[0].leaf_cap;
        }
        if (!gpu_build(&request, &chosen.result)) return -1;
        const int index = request.shape_count ? chosen.result.shape_index : probe;
        if (index < 0 || index >= int(muse38j::tree_shapes.size()) ||
                (request.shape_count && index >= request.shape_count)) return -1;
        const auto shape = muse38j::tree_shapes[index];
        if (!muse38j::tree_result_valid(chosen.result, shape, n, anchor, vocab)) return -1;
        chosen.expected = std::accumulate(chosen.result.score, chosen.result.score + shape.rows, 0.);
        chosen.gpu = true;
        return index;
    };

    trial chosen;
    int chosen_shape = try_gpu ? choose_gpu(chosen) : -1;
    if (chosen_shape >= 0 && validate) {
        trial reference;
        const int reference_shape = choose_cpu(reference);
        if (reference_shape < 0) return false;
        if (reference_shape != chosen_shape || !muse38j::tree_results_match(chosen.result, reference.result)) {
            std::fprintf(stderr, "Muse 38j tree validation mismatch CPU shape=%d CUDA shape=%d; using CPU\n",
                         reference_shape, chosen_shape);
            chosen = reference;
            chosen_shape = reference_shape;
        }
    } else if (chosen_shape < 0) {
        if (try_gpu && trace) {
            std::fprintf(stderr, "Muse 38j CUDA tree unavailable lattice=%d probe=%d; using CPU\n", n, probe);
        }
        chosen_shape = choose_cpu(chosen);
    }
    if (chosen_shape < 0 || (cfg.diagnostics && !parse_lattice())) return false;

    const auto & result = chosen.result;
    width = result.rows;
    lattice_width = n;
    leaves = result.leaves;
    deepest = result.deepest;
    race = false;
    conditioned = chosen.wide_pool || has_wide_row;
    built_38j = true;
    for (int row = 0; row < width; ++row) {
        parent[row] = result.parent[row];
        depth[row] = result.depth[row];
        pred[row] = result.pred[row];
        token[row] = result.token[row];
        score[row] = result.score[row];
        grafted[row] = chosen.graft[row];
        pool_size[row] = 0;
        if (cfg.diagnostics && depth[row] + 1 < n) {
            const auto & layout = lattice_rows[depth[row] + 1].packed;
            pool_size[row] = layout.width;
            for (int j = 0; j < pool_size[row]; ++j) pool[row][j] = llama_token(layout.ids[j]);
        }
    }
    if (adaptive) {
        budget_38j = round.budget;
        budget_region_38j = region;
        budget_shape_38j = chosen_shape;
        expected_38j = chosen.expected;
    }
    if (trace) {
        std::fprintf(stderr, "Muse 38j tree ctx=%lld phase=%d lattice=%d shape=%d rows=%d leaves=%d depth=%d expected=%.4f "
                             "probe=%d builder=%s fork_entries=%d alternate_tokens=%d recycle_source=%d\n",
                     static_cast<long long>(round.context_tokens), int(round.reasoning),
                     n, chosen_shape, width, leaves, deepest, chosen.expected, probe, chosen.gpu ? "cuda" : "cpu",
                     int(profile.size), second_count, int(recycle != nullptr));
    }
    return true;
}
