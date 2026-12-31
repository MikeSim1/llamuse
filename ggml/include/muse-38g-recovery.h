#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <cmath>
#include <string>

// Detect cycles in committed output only. A drafted sibling or a piece of the
// user's prompt must never arm a correction. Keep only the last 192 tokens.
namespace muse38g {
struct recovery {
    static constexpr int max_period = 32;
    static constexpr int capacity = max_period * 6;
    struct item {
        int32_t id;
        bool lexical;
    };
    std::array<item, capacity> history{};
    int cursor = 0;
    int count = 0;
    int cooldown = 0;
    int corrections = 0;
    int period = 0;

    const item & back(int offset) const {
        return history[(cursor + capacity - 1 - offset) % capacity];
    }

    int detect() const {
        for (int p = 1; p <= max_period; ++p) {
            const int needed = p == 1 ? 12 : (p < 5 ? 12 : 6) * p;
            if (count < needed || back(0).id != back(p).id) continue;
            bool lexical = false;
            int i = 0;
            for (; i < needed - p && back(i).id == back(i+p).id; ++i) {
                lexical |= back(i).lexical;
            }
            if (i == needed - p && lexical) return p;
        }
        return 0;
    }

    void accept(int32_t id, const std::string & piece, bool control) {
        if (control || id < 0) {
            count = period = cooldown = 0;
            return;
        }
        bool lexical = false;
        for (unsigned char c : piece) {
            lexical |= (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 128;
        }
        history[cursor] = {id, lexical};
        cursor = (cursor + 1) % capacity;
        if (count < capacity) ++count;
        if (cooldown > 0) --cooldown;
        // Recheck on each accepted row. A later token from the same verified
        // path can break the cycle before we reach a sampling boundary.
        period = cooldown == 0 && corrections < 8 ? detect() : 0;
    }

    bool pending() const { return period > 0; }
    int32_t take() {
        if (!pending()) return -1;
        const int32_t id = back(period-1).id;
        ++corrections;
        cooldown = 24;
        period = count = 0;
        return id;
    }
};

// Apply after the reasoning-budget filter, on a private candidate buffer.
// Leave forced selections alone. A sorted compact buffer must be re-sorted.
template<class Candidates>
bool skip_cycle(Candidates & c, int32_t id) {
    if (id < 0 || c.size < 2 || !c.data) return false;
    bool alternative = false;
    auto * repeated = static_cast<decltype(c.data)>(nullptr);
    for (std::size_t i = 0; i < c.size; ++i) {
        if (c.data[i].id == id) repeated = c.data + i;
        else if (std::isfinite(c.data[i].logit)) alternative = true;
    }
    if (!repeated || !alternative || !std::isfinite(repeated->logit)) return false;
    repeated->logit = -std::numeric_limits<float>::infinity();
    c.sorted = false;
    return true;
}
} // namespace muse38g
