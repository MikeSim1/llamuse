#pragma once

#include "../muse-38kn.h"
#include "dense-refresh-cost.h"

#include "../muse-38kn-question.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// No model or CUDA types here. A step counts committed tokens only: draft
// proposals must never be allowed to influence their own verification.
namespace dense_attention {
constexpr int page_rows = 256;
constexpr int maximum_rows = 1 << 20;
constexpr int maximum_pages = maximum_rows / page_rows;

inline int parameter(const char * name, int fallback, int lo, int hi, int align = 1) {
    const char * raw = std::getenv(name);
    if (!raw || !raw[0]) return fallback;
    char * end = nullptr;
    const long n = std::strtol(raw, &end, 10);
    return !*end && n >= lo && n <= hi && n % align == 0 ? int(n) : fallback;
}

inline bool enabled() {
    static const bool on = parameter("MUSE_LC_38C", 0, 0, 1) == 1;
    return on;
}

inline bool adaptive_refresh_enabled() {
    static const bool on = enabled() && parameter("MUSE_38J", 0, 0, 1) && parameter("MUSE_38J_REFRESH", 0, 0, 1);
    return on;
}

inline bool validate_refresh() {
    static const bool on = adaptive_refresh_enabled() && parameter("MUSE_38J_VALIDATE", 0, 0, 1);
    return on;
}

struct config {
    int threshold = parameter("MUSE_LC_38C_MIN_CONTEXT", 65536, 4096, maximum_rows, page_rows);
    int window    = parameter("MUSE_LC_38C_OBSERVE", 48, 8, 128, 8);
    int rows      = parameter("MUSE_LC_38C_ROWS", 24576, 4096, 131072, page_rows);
    int wide      = parameter("MUSE_LC_38C_WIDE", std::max(rows, 32768), rows, 131072, page_rows);
    int reserve   = parameter("MUSE_LC_38C_PROTECT", 75, 0, 100);
    int initial   = parameter("MUSE_LC_38C_INITIAL", 8, 0, 4096);
    int interval  = parameter("MUSE_LC_38C_REFRESH", 128, 0, maximum_rows);
    bool trace    = parameter("MUSE_LC_38C_TRACE", 0, 0, 1) != 0;
    bool adaptive = adaptive_refresh_enabled();
    bool cost_aware = adaptive && muse38kn::enabled(29);
};

inline const config & settings() {
    static const config c;
    return c;
}

struct anchors {
    int count = 0;
    int pages[12] = {};
};

struct step {
    uint64_t request = 0;
    int64_t remaining = -1;
    int64_t generated = 0;
    int batch = 0;
    int rows = 0;
    bool observe = false;
    bool refresh = false;
    anchors focus{};
    bool deferred = false;
    bool targeted = false;
    bool decode() const { return request && remaining < 0; }
    bool sparse() const { return decode() && rows > 0; }
};

struct schedule {
    uint64_t request = 0;
    int64_t last_generated = 0;
    int64_t last_refresh = 0;
    int last_batch = 0;
    int progress = 0;
    int rounds = 0;
    bool wide = false;
    uint64_t evidence_epoch = 1;
    int64_t evidence_at = 0;
    int64_t prior_refresh = 0;
    int verified_rounds = 0;
    bool notified = false;
    bool trusted = false;
    bool evaluated = false;
    bool periodic = false;
    bool evidence_stable = false;
    bool evidence_complete = false;
    refresh_cost_model costs;

    void forget_evidence() {
        ++evidence_epoch;
        evidence_stable = false;
        evidence_complete = false;
        evidence_at = 0;
        verified_rounds = 0;
    }

    void accept_evidence(int64_t generated, bool stable, bool complete = false) {
        evidence_at = generated;
        evidence_stable = stable;
        evidence_complete = complete;
    }

    void observe_cost(const config & c, const step & s, bool success, bool proven, int64_t elapsed_us,
                      const refresh_round_work & work) {
        if (!c.cost_aware || !c.adaptive || !c.interval || wide || !success || !trusted || !proven ||
                s.request != request || s.generated != last_generated || s.batch != last_batch ||
                !work.admits(s.refresh)) return;

        if (s.sparse()) {
            costs.record(s.batch, false, elapsed_us);
        } else if (s.refresh && evidence_complete && evidence_at == s.generated) {
            costs.record(s.batch, true, elapsed_us);
            // Credit a proven targeted scan near its periodic deadline. Recovery
            // calls have no trusted anchor and never reschedule the full pass.
            if (s.targeted && !periodic && evidence_stable && verified_rounds == 8 &&
                    s.generated - last_refresh >= c.interval - c.interval/4 &&
                    costs.interval(s.batch, c.interval) > c.interval) {
                last_refresh = s.generated;
            }
        }
    }

    bool begin_verify(step & s, bool safe) {
        notified = true;
        trusted = safe;
        if (safe) return false;
        forget_evidence();
        return force_periodic(s);
    }

    bool force_periodic(step & s) {
        if (!s.deferred) return false;
        prior_refresh = last_refresh;
        last_refresh = s.generated;
        periodic = true;
        s.deferred = false;
        s.rows = 0;
        s.refresh = true;
        return true;
    }

    void finish_verify(bool success) {
        evaluated = success && trusted;
        if (!evaluated) {
            if (periodic) last_refresh = prior_refresh;
            if (trusted) forget_evidence();
        }
        periodic = false;
    }

    step next(const config & c, uint64_t id, int64_t remaining, int64_t generated, int batch) {
        if (!id || batch < 1) return {};
        if (request != id || remaining >= 0 || generated < last_generated) {
            const uint64_t epoch = evidence_epoch + 1;
            *this = {};
            request = id;
            evidence_epoch = epoch;
        }
        step s{id, remaining, generated, batch};
        if (remaining >= 0) {
            s.observe = remaining <= c.window && batch <= muse38kn::question::width();
            return s;
        }
        // The new committed count describes the previous verifier call.
        // A one-row decoder has no draft proposals to accept or reject.
        const int64_t committed = generated - last_generated;
        if (c.adaptive) {
            if (evaluated && last_generated > 0 && committed >= std::min(2, last_batch) && committed <= last_batch) {
                verified_rounds = std::min(verified_rounds + 1, 8);
            } else {
                verified_rounds = 0;
            }
        }
        if (last_batch > 1 && last_generated && committed > 0 && (!c.adaptive || !notified || evaluated)) {
            // A sustained drop in committed tokens per round widens the
            // historical window. Hysteresis avoids allocation/shape churn.
            progress += int(std::min<int64_t>(committed, 16));
            if (++rounds == 8) {
                if (progress < 20) wide = true;
                if (progress >= 28) wide = false;
                rounds = progress = 0;
            }
        }
        last_generated = generated;
        last_batch = batch;
        notified = trusted = evaluated = periodic = false;
        if (generated <= c.initial || batch > 64) return s;
        const int64_t nominal = wide ? std::max(1, c.interval/2) : c.interval;
        const bool extend = c.adaptive && c.interval && !wide && evidence_stable && verified_rounds == 8 &&
                generated >= evidence_at && generated - evidence_at < int64_t(c.interval)*2;
        const int64_t period = !extend ? nominal :
                c.cost_aware ? costs.interval(batch, nominal) : nominal*2;
        if (c.interval && generated - last_refresh >= period) {
            prior_refresh = last_refresh;
            last_refresh = generated;
            periodic = true;
            s.refresh = true;
        } else {
            s.rows = wide ? c.wide : c.rows;
            s.deferred = period > nominal && generated - last_refresh >= nominal;
        }
        return s;
    }
};
} // namespace dense_attention
