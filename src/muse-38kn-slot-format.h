#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace muse38kn_slot {

constexpr uint32_t shared_version = 5;
constexpr uint64_t inline_offset = std::numeric_limits<uint64_t>::max();
constexpr uint64_t max_payload = UINT64_C(64) << 30;
constexpr size_t comparison_block = 1u << 20;
constexpr size_t max_inline_buffer = 64u << 10;
constexpr size_t max_identity_words = 512;
constexpr size_t max_extents = 256;
constexpr size_t max_records = 1u << 20;

using object_id = std::array<uint8_t, 16>;
using identity = std::vector<uint64_t>;

struct view {
    const uint8_t * data = nullptr;
    size_t size = 0;
    bool (*copy_bytes)(void *, const void *, size_t) = nullptr;
    bool (*equal_bytes)(const void *, const void *, size_t, bool &) = nullptr;

    bool contains(uint64_t offset, uint64_t len) const {
        return offset <= size && len <= size - offset;
    }

    void copy(void * dst, size_t offset, size_t length) const {
        if (!contains(offset, length)) {
            throw std::runtime_error("truncated mapped KV file");
        }
        if (length == 0) {
            return;
        }
        if (copy_bytes) {
            if (!copy_bytes(dst, data + offset, length)) {
                throw std::runtime_error("cannot read mapped KV file");
            }
        } else {
            std::memcpy(dst, data + offset, length);
        }
    }

    bool equal(const void * other, uint64_t offset, size_t length) const {
        if (!contains(offset, length)) {
            return false;
        }
        if (equal_bytes) {
            bool matches = false;
            return equal_bytes(other, data + offset, length, matches) && matches;
        }
        return std::memcmp(other, data + offset, length) == 0;
    }
};

struct extent {
    uint64_t offset;
    size_t size;
};

struct record {
    uint64_t length;
    uint64_t offset;
};

static_assert(sizeof(record) == 16, "unexpected shared slot record layout");

inline void require(bool predicate, const char * message) {
    if (!predicate) {
        throw std::runtime_error(message);
    }
}

inline size_t matching_prefix(const void * source, size_t length, view anchor, extent previous) {
    if (!anchor.contains(previous.offset, previous.size)) {
        return 0;
    }
    const size_t limit = std::min(length, previous.size);
    const auto * current = static_cast<const uint8_t *>(source);
    size_t prefix = 0;
    while (prefix < limit) {
        const size_t count = std::min(comparison_block, limit - prefix);
        if (!anchor.equal(current + prefix, previous.offset + prefix, count)) {
            break;
        }
        prefix += count;
    }
    return prefix;
}

// File positions count on-disk bytes. The stream keeps a separate logical
// position because reference records have no inline payload.
template<class File>
class writer {
public:
    explicit writer(File & output) : output(output) {
        pending.reserve(max_inline_buffer);
    }

    void write(const void * source, size_t length) {
        if (length == 0) {
            return;
        }
        const auto * bytes = static_cast<const uint8_t *>(source);
        if (length >= max_inline_buffer) {
            flush();
            push(length, inline_offset);
            output.write_raw(bytes, length);
            return;
        }
        if (length > max_inline_buffer - pending.size()) {
            flush();
        }
        pending.insert(pending.end(), bytes, bytes + length);
    }

    void reference(extent run) {
        require(run.size && run.offset != inline_offset, "invalid shared slot write reference");
        flush();
        push(run.size, run.offset);
    }

    void finish() {
        flush();
        const record end{0, inline_offset};
        output.write_raw(&end, sizeof(end));
    }

    size_t logical_size() const {
        return logical + pending.size();
    }

private:
    void flush() {
        if (!pending.empty()) {
            push(pending.size(), inline_offset);
            output.write_raw(pending.data(), pending.size());
            pending.clear();
        }
    }

    void push(size_t length, uint64_t offset) {
        require(length <= max_payload - logical && count < max_records, "shared slot payload is too large");
        const record entry{length, offset};
        output.write_raw(&entry, sizeof(entry));
        logical += length;
        ++count;
    }

    File & output;
    std::vector<uint8_t> pending;
    size_t logical = 0;
    size_t count = 0;
};

template<class File>
class reader {
public:
    reader(File & input, view anchor, size_t first_anchor_offset) :
        input(input), anchor(anchor), first_anchor_offset(first_anchor_offset) {}

    // Return the anchor extent at the beginning of this read when present.
    // A partial extent can be followed by an inline suffix.
    extent read(void * destination, size_t length) {
        extent prefix{0, 0};
        auto * bytes = static_cast<uint8_t *>(destination);
        size_t remaining = length;
        require(length <= max_payload - logical, "invalid shared slot read length");
        while (remaining) {
            if (!record_left) {
                advance();
            }
            require(record_left != 0, "truncated shared slot payload");
            const size_t count = std::min(record_left, remaining);
            if (reference_offset == inline_offset) {
                input.read_raw(bytes, count);
            } else {
                if (remaining == length) {
                    prefix = {reference_offset, count};
                }
                anchor.copy(bytes, static_cast<size_t>(reference_offset), count);
                reference_offset += count;
            }
            record_left -= count;
            bytes += count;
            remaining -= count;
        }
        logical += length;
        return prefix;
    }

    void skip(size_t length) {
        require(length <= max_payload - logical, "invalid shared slot skip length");
        logical += length;
        while (length != 0) {
            if (!record_left) {
                advance();
            }
            require(record_left != 0, "truncated shared slot payload");
            const size_t chunk = std::min(record_left, length);
            if (reference_offset == inline_offset) {
                input.seek(input.tell() + chunk, SEEK_SET);
            } else {
                reference_offset += chunk;
            }
            record_left -= chunk;
            length -= chunk;
        }
    }

    void finish() {
        require(record_left == 0 && !at_end, "unused data in shared slot record");
        advance();
        require(at_end, "missing shared slot end marker");
    }

    void validate_records() {
        do {
            advance();
            if (reference_offset == inline_offset && record_left) {
                input.seek(input.tell() + record_left, SEEK_SET);
            }
            record_left = 0;
        } while (!at_end);
    }

    size_t logical_size() const {
        return logical;
    }

private:
    void advance() {
        require(!at_end, "read beyond shared slot payload");
        require(input.tell() <= input.size() && sizeof(record) <= input.size() - input.tell(),
                "truncated shared slot record");
        record entry{};
        input.read_raw(&entry, sizeof(entry));
        if (entry.length == 0) {
            require(entry.offset == inline_offset, "invalid shared slot end marker");
            at_end = true;
            return;
        }
        require(entry.length <= max_payload - enumerated && record_count < max_records,
                "invalid shared slot record length");
        if (entry.offset == inline_offset) {
            require(input.tell() <= input.size() && entry.length <= input.size() - input.tell(),
                    "truncated shared slot inline data");
        } else {
            require(entry.offset >= first_anchor_offset && anchor.contains(entry.offset, entry.length),
                    "invalid shared slot anchor extent");
        }
        reference_offset = entry.offset;
        record_left = static_cast<size_t>(entry.length);
        enumerated += record_left;
        ++record_count;
    }

    File & input;
    view anchor;
    size_t first_anchor_offset;
    size_t logical = 0;
    size_t enumerated = 0;
    size_t record_count = 0;
    size_t record_left = 0;
    uint64_t reference_offset = inline_offset;
    bool at_end = false;
};

} // namespace muse38kn_slot
