#pragma once
#include "muse-adaptive.h"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>

namespace muse_next {
// One owner per request. Only learn a verified result when the next anchor
// confirms the server actually consumed it. Counters never include the anchor
// for the current tree, which is supplied separately as path[0].
class request_state {
    using clock = std::chrono::steady_clock;
    int position = -1, width = 0, count = 0;
    bool sampled = false, in_flight = false;
    std::int32_t expected = -1;
    std::array<std::int32_t,16> pending{};
    clock::time_point started{};
    muse_adaptive::policy policy;
public:
    static std::unique_ptr<request_state> create() {
        const char * value = std::getenv("MUSE_NEXT_HISTORY");
        if (value && value[0]=='1' && value[1]==0) return std::make_unique<request_state>();
        return {};
    }
    int begin(int pos, std::int32_t anchor, int n, bool is_sampled,
              clock::time_point now = clock::now()) {
        const double ms = std::chrono::duration<double,std::milli>(now-started).count();
        if (!in_flight && count > 0 && pos > position && pos-position == count &&
            anchor == expected && is_sampled == sampled && ms > 0 && ms < 2000) {
            policy.observe(width,pending.data(),count,ms,sampled);
        } else policy.reset();
        count = 0;
        expected = -1;
        position = pos;
        started = now;
        width = n;
        pending[0] = anchor;
        sampled = is_sampled;
        in_flight = pos >= 0 && anchor >= 0 && (n == 8 || n == 16);
        return in_flight ? policy.leaf_limit(n,is_sampled) : n/2;
    }
    void finish(int pos, int n, const std::int32_t * output, std::size_t size) {
        const bool ok = in_flight && pos == position && n == width && output &&
                        size > 0 && size <= pending.size() && size <= std::size_t(width);
        in_flight = false;
        count = 0;
        if (!ok) return;
        for (std::size_t i=0; i<size; ++i) {
            if (output[i] < 0) return;
            if (i+1 < size) pending[i+1] = output[i];
        }
        expected = output[size-1];
        count = int(size);
    }
    auto continuation(const std::int32_t * path, std::size_t len) const {
        return policy.continuation(path,len);
    }
    template<class Index, class Token>
    void reweight(int parent_row, int depth, const Index * parent, const Token * token,
                  const float * ids, int k, double * value, double & sum) const {
        if (!in_flight || depth < 1 || depth >= width || !parent || !token || !ids ||
            !value || !(sum > 0) || k <= 0) return;
        std::int32_t path[16];
        for (int i=depth; i-->0;) {
            if (parent_row < 0 || parent_row >= width) return;
            path[i] = token[parent_row];
            parent_row = parent[parent_row];
        }
        if (parent_row != -1 || path[0] != pending[0]) return;
        const auto hint = continuation(path,depth);
        if (hint.token < 0 || hint.multiplier == 1.) return;
        for (int j=0; j<k; ++j) {
            if (ids[j] == float(hint.token)) {
                // Preserve estimated probability mass outside the top-k set.
                sum += value[j]*(hint.multiplier-1.);
                value[j] *= hint.multiplier;
            }
        }
    }
};

// A slot copy must never share a different slot's learned history.
struct request_owner {
    std::unique_ptr<request_state> ptr;
    request_owner() = default;
    request_owner(const request_owner & rhs) {
        if (rhs.ptr) ptr = std::make_unique<request_state>(*rhs.ptr);
    }
    request_owner & operator=(const request_owner & rhs) {
        if (this != &rhs) {
            request_owner other(rhs);
            ptr.swap(other.ptr);
        }
        return *this;
    }
    request_owner(request_owner &&) noexcept = default;
    request_owner & operator=(request_owner &&) noexcept = default;
    void reset() { ptr = request_state::create(); }
};
} // namespace muse_next
