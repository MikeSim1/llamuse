#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <memory>
#include <vector>

namespace muse_hidraft {

constexpr int32_t page_rows = 256;
constexpr int32_t sample_stride = 16;
constexpr int32_t samples = page_rows / sample_stride;
constexpr int32_t stage_rows = 256;
constexpr int32_t max_evidence_pages = 64;
constexpr int32_t max_positions = 1048576;
constexpr size_t max_host_bytes = 768 * size_t{1024} * 1024;

struct page {
    uint16_t valid = 0;
    std::vector<uint8_t> data;
};

class archive {
public:
    static bool anchor(int32_t position) {
        return 0 <= position && position < max_positions && position % sample_stride == 0;
    }

    explicit archive(size_t bytes_per_sample) : row_bytes(bytes_per_sample) {}

    using positions = std::array<int32_t, stage_rows>;
    using rows = std::array<const uint8_t *, stage_rows>;

    int select(const int32_t * starts, int count, int32_t limit, positions & pos, rows & data) const {
        std::array<int32_t, max_evidence_pages * samples> available;
        std::bitset<max_positions / sample_stride> seen;
        int found = 0;
        for (int i = 0; i < std::min(count, max_evidence_pages); ++i) {
            const int32_t start = starts[i];
            if (start < 0 || start >= max_positions || start >= limit) {
                continue;
            }
            const int32_t begin = (start + sample_stride - 1) / sample_stride * sample_stride;
            const int32_t end = std::min({start + page_rows, limit, max_positions});
            for (int32_t p = begin; p < end; p += sample_stride) {
                const int32_t index = p / sample_stride;
                if (!seen[index] && lookup(p)) {
                    seen.set(index);
                    available[found++] = p;
                }
            }
        }
        // The target emits selected pages in physical order. Spread the
        // archive budget across the full selection instead of keeping its start.
        const int n = std::min(found, stage_rows);
        for (int i = 0; i < n; ++i) {
            pos[i] = available[i * found / n];
            data[i] = lookup(pos[i]);
        }
        return n;
    }

    uint8_t * acquire(int32_t position) {
        if (!anchor(position) || row_bytes == 0 || row_bytes > max_host_bytes / samples) {
            return nullptr;
        }
        auto & entry = pages[position / page_rows];
        if (!entry) {
            const size_t bytes = row_bytes * samples;
            if (bytes > max_host_bytes - bytes_allocated) {
                return nullptr;
            }
            auto fresh = std::make_unique<page>();
            fresh->data.resize(bytes);
            entry = std::move(fresh);
            bytes_allocated += bytes;
        }
        const int index = position % page_rows / sample_stride;
        entry->valid &= ~(uint16_t{1} << index);
        return entry->data.data() + index * row_bytes;
    }

    void publish(int32_t position) {
        pages[position / page_rows]->valid |= uint16_t{1} << (position % page_rows / sample_stride);
    }

    const uint8_t * lookup(int32_t position) const {
        if (!anchor(position)) {
            return nullptr;
        }
        const auto & entry = pages[position / page_rows];
        const int index = position % page_rows / sample_stride;
        if (!entry || !(entry->valid & (uint16_t{1} << index))) {
            return nullptr;
        }
        return entry->data.data() + index * row_bytes;
    }

    void erase(int32_t first, int32_t last) {
        first = std::max(0, first);
        last = std::min(max_positions, last);
        if (last <= first) {
            return;
        }
        for (int32_t p = first / page_rows; p <= (last - 1) / page_rows; ++p) {
            auto & entry = pages[p];
            if (!entry) {
                continue;
            }
            for (int i = 0; i < samples; ++i) {
                const int32_t position = p * page_rows + i * sample_stride;
                if (first <= position && position < last) {
                    entry->valid &= ~(uint16_t{1} << i);
                }
            }
            if (!entry->valid) {
                bytes_allocated -= entry->data.size();
                entry.reset();
            }
        }
    }

    void clear() {
        erase(0, max_positions);
    }

    const size_t row_bytes;

private:
    size_t bytes_allocated = 0;
    std::array<std::unique_ptr<page>, max_positions / page_rows> pages;
};

}
