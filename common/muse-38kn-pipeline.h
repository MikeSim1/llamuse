#pragma once

#include "../ggml/src/muse-38kn.h"
#include "llama.h"
#include "muse-38j-pool.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <new>
#include <vector>

namespace muse38kn::pipeline {

constexpr int max_block = 16;

struct prediction {
    llama_pos next = -1;
    std::array<llama_token, max_block> expected{};
    int count = 0;

    explicit operator bool() const { return count > 0; }
};

// Predict where verification will leave the tree and the token it will emit.
template<typename ValidToken>
prediction predict(llama_pos base, int rows, const int * parents, const int * depths, const int * predecessors,
        const llama_token * tokens, const double * reach, const float * lattice, int lattice_rows, int stride,
        int vocab_size, ValidToken valid_token) {
    prediction result;
    if (!lattice || base <= 0 || base > INT32_MAX - max_block * 2 ||
            rows < 2 || rows > max_block || lattice_rows < rows || lattice_rows > max_block ||
            stride < muse38j_pool::narrow_values || vocab_size <= 0) {
        return result;
    }
    double best = 0.12;
    const bool pooled = stride > muse38j_pool::marker_offset && lattice[muse38j_pool::marker_offset] == muse38j_pool::active_marker;
    for (int row = 1; row < rows; ++row) {
        const int depth = depths[row];
        if (depth < 1 || depth >= lattice_rows - 1 || predecessors[row] < 0 ||
                !std::isfinite(reach[row]) || reach[row] <= best || reach[row] > 1.) {
            continue;
        }
        const int successor = depth + 1;
        const float * data = lattice + size_t(successor) * stride;
        const auto layout = muse38j_pool::read_row(data, pooled ? stride : muse38j_pool::narrow_values);
        if (predecessors[row] >= layout.predecessors) {
            continue;
        }
        const float * scores = layout.scores + size_t(predecessors[row]) * layout.width;
        const float peak = *std::max_element(scores, scores + layout.width);
        if (!std::isfinite(peak)) {
            continue;
        }

        double total = 0.;
        float leading_score = -INFINITY;
        llama_token exit = LLAMA_TOKEN_NULL;
        for (int j = 0; j < layout.width; ++j) {
            const float score = scores[j];
            if (!std::isfinite(score)) {
                total = 0.;
                break;
            }
            total += std::exp(double(score) - peak);
            const float id = layout.ids[j];
            if (!(id >= 0.f && double(id) < vocab_size) || std::trunc(id) != id || score < leading_score) {
                continue;
            }
            const auto token = static_cast<llama_token>(id);
            if (!valid_token(token)) {
                continue;
            }
            bool child = false;
            for (int i = row + 1; i < rows; ++i) {
                if (parents[i] == row && tokens[i] == token) {
                    child = true;
                    break;
                }
            }
            if (!child && (score > leading_score || exit == LLAMA_TOKEN_NULL || token < exit)) {
                leading_score = score;
                exit = token;
            }
        }
        if (exit == LLAMA_TOKEN_NULL || total <= 0.) {
            continue;
        }
        const double probability = reach[row] * std::exp(double(leading_score) - peak) / total;
        if (!(probability > best)) {
            continue;
        }

        prediction candidate;
        int child = row;
        for (int i = depth - 1; i >= 0; --i) {
            if (child <= 0 || child >= rows || depths[child] != i + 1 ||
                    parents[child] < 0 || parents[child] >= child) {
                child = -1;
                break;
            }
            candidate.expected[i] = tokens[child];
            child = parents[child];
        }
        if (child == 0) {
            candidate.expected[depth] = exit;
            candidate.count = successor;
            candidate.next = base + successor;
            best = probability;
            result = candidate;
        }
    }
    return result;
}

struct state {
    bool ready_for_probe() const { return cooldown == 0; }

    // A hit skips work on the selected arm. A probe bills part of the next
    // round to this one. Neither is an independent sample of draft cost.
    void start_round() {
        initial_probes = probes;
        initial_hits = hits;
    }
    bool isolated_cost() const { return probes == initial_probes && hits == initial_hits; }

    // One completed packet is owned by one request and anchored to one tree exit.
    bool begin(uint64_t id, prediction plan, int rows, int stride) {
        discard();
        if (!id || plan.next <= 0 || !plan || plan.count > max_block ||
                (rows != 8 && rows != max_block) || stride < muse38j_pool::narrow_values || stride > 65536) {
            return false;
        }
        try {
            lattice.resize(size_t(rows) * stride);
        } catch (const std::bad_alloc &) {
            return false;
        }
        request = id;
        expected = plan;
        block = rows;
        columns = stride;
        return true;
    }

    void finish(uint64_t id, llama_pos next, const llama_token * tokens, size_t count) {
        if (stage == status::queued && id == request && next == expected.next && tokens &&
                count == size_t(expected.count) && std::equal(tokens, tokens + count, expected.expected.begin())) {
            stage = status::ready;
            return;
        }
        if (stage == status::queued || stage == status::ready) {
            miss();
            return;
        }
        discard();
        if (cooldown > 0) --cooldown;
    }

    const float * claim(llama_pos next, llama_token token, int rows, int stride) {
        if (stage != status::ready) return nullptr;
        if (next != expected.next || token != expected.expected[expected.count - 1] ||
                rows != block || stride != columns) {
            miss();
            return nullptr;
        }
        stage = status::consumed;
        misses = 0;
        ++hits;
        return lattice.data();
    }

    const float * consumed() const {
        return stage == status::consumed ? lattice.data() : nullptr;
    }

    // A lookahead packet has no same-round device capture.
    const void * device_lattice_owner(const void * draft_context) const {
        return stage == status::consumed ? nullptr : draft_context;
    }

    void queued() {
        ++probes;
        stage = status::queued;
    }

    void failed() {
        ++probes;
        miss();
    }

    void discard() {
        request = 0;
        expected = {};
        block = columns = 0;
        lattice.clear();
        stage = status::idle;
    }

    uint64_t probes = 0;
    uint64_t hits = 0;
    std::vector<float> lattice;

private:
    uint64_t initial_probes = 0;
    uint64_t initial_hits = 0;
    enum class status { idle, queued, ready, consumed };
    status stage = status::idle;
    uint64_t request = 0;
    prediction expected;
    int block = 0;
    int columns = 0;
    int misses = 0;
    int cooldown = 0;

    void miss() {
        ++misses;
        if (misses >= 2) {
            cooldown = 12 << std::min(3, misses - 2);
        }
        discard();
    }
};

} // namespace muse38kn::pipeline
