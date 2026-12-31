#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#define MUSE_K_HD __host__ __device__
#else
#define MUSE_K_HD
#endif

namespace muse38k {

inline bool flag(const char * name) {
    const char * raw = std::getenv(name);
    return raw && !std::strcmp(raw, "1");
}

inline bool active() {
    static const bool value = flag("MUSE_38I") && flag("MUSE_38K");
    return value;
}

inline bool fused() {
    static const bool value = active() && flag("MUSE_38K_FUSED");
    return value;
}

inline bool full_prefill() {
    static const bool value = active() && flag("MUSE_38K_FULL_PREFILL");
    return value;
}

inline bool validation() {
    static const bool value = active() && flag("MUSE_38K_VALIDATE");
    return value;
}

struct options {
    bool dual;
    bool groups;
    bool rerank;
    bool span;
};

inline options settings() {
    static const options value{flag("MUSE_38K_DUAL"), flag("MUSE_38K_GROUPS"),
                               flag("MUSE_38K_RERANK"), flag("MUSE_38K_SPAN")};
    return active() ? value : options{};
}

constexpr int page_size = 256;
constexpr int capacity = 32;
constexpr int max_channels = 4;
constexpr unsigned priority = 0xfffffffeu; // 0xffffffff belongs to protected, sink and recent pages.

struct plan {
    int first, stop;
    int count, promote;
    int channels;
    bool dual, groups, rerank, span;
};

// Retain at least half of the non-reserved slots for the original bound ranking.
// Physical page 0 can be a real candidate. Only a zero packed key denotes absence.
inline plan make_plan(options opt, int pages, int take, int sinks, int recent, int reserve, bool decode) {
    const bool sample = decode && (opt.rerank || opt.span);
    if ((!sample && !opt.dual && !opt.groups) || pages < 1 || pages > 4096 ||
            take < 1 || take >= pages || sinks < 0 || recent < 0 || reserve < 0 ||
            sinks > take || recent > take-sinks || reserve > take-sinks-recent) return {};
    const int free = take - sinks - recent - reserve;
    if (free < 2) return {};
    const int quota = free/2 < capacity/2 ? free/2 : capacity/2;
    const int limit = free*2 < capacity ? free*2 : capacity;
    return {sinks, pages-recent, limit, quota, (opt.dual ? 2 : 1)*(opt.groups ? 2 : 1),
            opt.dual, opt.groups, sample && opt.rerank, sample && opt.span};
}

MUSE_K_HD inline unsigned ordered(unsigned bits) {
    return bits ^ (bits & 0x80000000u ? 0xffffffffu : 0x80000000u);
}

MUSE_K_HD inline uint64_t packed(unsigned rank, unsigned index) {
    return (uint64_t(rank) << 32) | index;
}

MUSE_K_HD inline int neighbor(const plan & p, int page, int row) {
    if (!p.span || page < p.first || page >= p.stop || row < 0 || row >= page_size) return -1;
    if (row == 0 && page > p.first) return page-1;
    if (row >= page_size-4 && page+1 < p.stop) return page+1;
    return -1;
}

struct shortlist {
    int count;
    int ids[capacity];

    MUSE_K_HD bool add(int id, int limit) {
        if (id < 0 || count >= limit || count >= capacity) return false;
        for (int i = 0; i < count; ++i) if (ids[i] == id) return false;
        ids[count++] = id;
        return true;
    }
};

struct lanes {
    uint64_t top[max_channels][capacity];
};

// Start with one nomination per stream. A group with a pronounced query-specific
// peak receives one extra nomination every other round. Equal ranges use equal quotas.
MUSE_K_HD inline int preference(float a, float b) {
    if (a > 1.5f*b && a > 1e-6f) return 0;
    if (b > 1.5f*a && b > 1e-6f) return 1;
    return -1;
}

MUSE_K_HD inline void combine(const plan & p, const lanes & ranks, int favored, shortlist & out) {
    out.count = 0;
    int cursor[max_channels] = {};
    for (int round = 0; round < p.count && out.count < p.count; ++round) {
        for (int c = 0; c < p.channels; ++c) {
            const int n = p.groups && (c & 1) == favored && (round & 1) ? 2 : 1;
            for (int j = 0; j < n && cursor[c] < p.count; ++j) {
                const uint64_t key = ranks.top[c][cursor[c]++];
                if (key) out.add(int(uint32_t(key)), p.count);
            }
        }
    }
}

// Sorted hits encode a candidate index and physical in-page row. A span
// must be anchored to a promoted page. Never let neighbors exhaust the budget.
MUSE_K_HD inline void choose(const plan & p, const shortlist & input, const uint64_t * hits, shortlist & out) {
    out.count = 0;
    const int span_limit = p.promote/3;
    int added = 0;
    for (int i = 0; i < input.count && out.count < p.promote; ++i) {
        const int idx = p.rerank ? int((hits[i] >> 8) & 0xffffu) : i;
        if (idx >= input.count || ((p.rerank || p.span) && !hits[i])) continue;
        const int id = input.ids[idx];
        if (id < p.first || id >= p.stop) continue;
        out.add(id, p.promote);
        if (p.span && added < span_limit && out.add(neighbor(p, id, int(hits[i] & 255u)), p.promote)) ++added;
    }
}

} // namespace muse38k

#undef MUSE_K_HD
