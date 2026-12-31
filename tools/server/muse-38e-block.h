#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

// Split a unit-rate exponential race into a revealed part shared with the
// drafter and a hidden part. Integrate out the hidden race at every prefix.
// All probabilities below are conditional on the same position-keyed field.
namespace muse38e {

struct distribution {
    static constexpr int cap = 128;
    int count = 0;
    int32_t ids[cap];
    double p[cap];

    template<class Data, class Draw>
    bool set(const Data * data, size_t n, int32_t fallback, double rho, Draw draw) {
        count = 0;
        double sum = 0, best = std::numeric_limits<double>::infinity();
        int winner = -1;
        for (size_t i = 0; i < n; ++i) {
            const auto & t = data[i];
            if (!(t.p > 0)) continue;
            if (count >= cap || !std::isfinite(t.p)) return false;
            ids[count] = t.id;
            p[count] = t.p;
            sum += t.p;
            const double time = draw(t.id) / t.p;
            if (winner < 0 || time < best || (time == best && t.id < ids[winner])) {
                best = time;
                winner = count;
            }
            ++count;
        }
        if (winner < 0) {
            if (fallback < 0) return false;
            count = 1;
            ids[0] = fallback;
            p[0] = 1;
            return true;
        }
        // The hidden race wins with probability 1-exp(-m*(1-rho)/rho),
        // where m is the minimum draw divided by the normalized probability.
        const double fresh = rho == 0 ? 1 : -std::expm1(-best * sum * (1 - rho) / rho);
        for (int j = 0; j < count; ++j) p[j] *= fresh / sum;
        p[winner] += 1 - fresh;
        return true;
    }

    int32_t pick(double u) const {
        int32_t last = -1;
        for (int i = 0; i < count; ++i) {
            if (!(p[i] > 0)) continue;
            last = ids[i];
            if (u < p[i]) break;
            u -= p[i];
        }
        return last;
    }
};

// Score complete path/exit pairs. A matching child propagates joint mass
// instead of emitting an exit. Only one uniform is consumed for the block.
template<int Rows>
struct joint {
    double reach[Rows] = {1.0};
    double total = 0;
    int count = 0;
    struct exit { double cdf; int row; int32_t id; };
    std::array<exit, Rows * distribution::cap> exits;
    int evaluated = 0;

    void add(int i, int n, const int * parent, const int32_t * token, const distribution & law) {
        ++evaluated;
        for (int j = 0; j < law.count; ++j) {
            const double mass = reach[i] * law.p[j];
            if (!(mass > 0)) continue;
            int child = i + 1;
            for (; child < n; ++child) {
                if (parent[child] == i && token[child] == law.ids[j]) break;
            }
            if (child < n) {
                reach[child] += mass;
            } else {
                total += mass;
                exits[count++] = {total, i, law.ids[j]};
            }
        }
    }

    const exit * pick(double u) const {
        if (!count || !std::isfinite(total) || std::abs(total - 1.0) > 1.e-8) return nullptr;
        for (int i = 0; i < count - 1; ++i) {
            if (u * total < exits[i].cdf) return &exits[i];
        }
        return &exits[count - 1];
    }
};
} // namespace muse38e
