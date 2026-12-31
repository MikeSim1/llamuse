#pragma once

#include "muse-38kn-slot-format.h"
#include "../ggml/src/muse-38kn.h"

#include <cstdlib>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>

namespace muse38kn_slot {

constexpr uint32_t legacy_appendix = 1;
constexpr uint32_t identified_appendix = 2;

inline bool calibrated_draft() {
    static const bool enabled = [] {
        const auto * value = std::getenv("MUSE_38KN_CALIBRATED_DRAFT");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

inline bool require_draft_identity() {
    return calibrated_draft() || muse38kn::enabled(30) || muse38kn::enabled(31);
}

struct appendix_policy {
    bool shared_snapshot;
    bool require_identity;
    identity loaded_draft;

    uint32_t version() const {
        return shared_snapshot ? identified_appendix : legacy_appendix;
    }

    bool write_draft() const {
        return shared_snapshot ? !loaded_draft.empty() : !require_identity;
    }

    bool use_draft(uint32_t version, const identity & saved) const {
        if (version == identified_appendix) {
            return shared_snapshot && !loaded_draft.empty() && saved == loaded_draft;
        }
        return version == legacy_appendix && !shared_snapshot && !require_identity;
    }
};

inline bool read_bytes(std::istream & stream, void * data, size_t size, size_t available, size_t & used) {
    if (used > available || size > available - used ||
            size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    if (size && !stream.read(static_cast<char *>(data), static_cast<std::streamsize>(size))) {
        return false;
    }
    used += size;
    return true;
}

inline bool write_draft_identity(std::ostream & stream, const identity & words, size_t & written) {
    if (words.size() > max_identity_words) {
        return false;
    }
    const auto count = static_cast<uint32_t>(words.size());
    stream.write(reinterpret_cast<const char *>(&count), sizeof(count));
    if (count) {
        stream.write(reinterpret_cast<const char *>(words.data()), count * sizeof(uint64_t));
    }
    written += sizeof(count) + count * sizeof(uint64_t);
    return stream.good();
}

inline bool read_draft_identity(std::istream & stream, identity & words, size_t available, size_t & used) {
    uint32_t count = 0;
    if (!read_bytes(stream, &count, sizeof(count), available, used) || count > max_identity_words ||
            count > (available - used) / sizeof(uint64_t)) {
        return false;
    }
    words.resize(count);
    return read_bytes(stream, words.data(), count * sizeof(uint64_t), available, used);
}

template<typename Buffer>
bool read_draft_blob(std::istream & stream, Buffer & out, size_t available, size_t & used, bool keep) {
    uint64_t size = 0;
    if (!read_bytes(stream, &size, sizeof(size), available, used) || size > available - used ||
            size > uint64_t(std::numeric_limits<std::streamoff>::max())) {
        return false;
    }
    if (keep) {
        out.resize(static_cast<size_t>(size));
        return read_bytes(stream, out.data(), out.size(), available, used);
    }
    out.clear();
    if (size && !stream.seekg(static_cast<std::streamoff>(size), std::ios::cur)) {
        return false;
    }
    used += static_cast<size_t>(size);
    return true;
}

} // namespace muse38kn_slot
