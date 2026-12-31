#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace muse_iq2_pack {

// Canonical GGML IQ2_S block. The CUDA backend may use its own repacking.
constexpr unsigned block_bytes = 82;
constexpr unsigned block_elements = 256;
constexpr unsigned tile_blocks = 32;
constexpr unsigned sparse_flag = 128;

template<class GgmlBlock>
constexpr bool canonical_layout_matches() {
    return sizeof(GgmlBlock) == block_bytes &&
        offsetof(GgmlBlock, d) == 0 && sizeof(GgmlBlock::d) == 2 &&
        offsetof(GgmlBlock, qs) == 2 && sizeof(GgmlBlock::qs) == 64 &&
        offsetof(GgmlBlock, qh) == 66 && sizeof(GgmlBlock::qh) == 8 &&
        offsetof(GgmlBlock, scales) == 74 && sizeof(GgmlBlock::scales) == 8;
}

struct Layout {
    uint8_t index[block_bytes]{};
    uint8_t fill[block_bytes]{};
    unsigned sparse = 0;
    unsigned dense = 0;
};

struct PackedMatrix {
    Layout layout;
    unsigned rows;
    unsigned blocks_per_row;
    unsigned tiles_per_row;
    // Starts in 32-bit words. Each tile is independently addressable.
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> payload;

    std::size_t storage_bytes() const {
        return sizeof(Layout) + sizeof(rows) * 3 +
            sizeof(uint32_t) * (offsets.size() + payload.size());
    }
};

constexpr unsigned align4(unsigned bytes) { return (bytes + 3) & ~3u; }

inline uint32_t load_le(const uint8_t *ptr, unsigned bytes) {
    uint32_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) value |= uint32_t(ptr[i]) << (8 * i);
    return value;
}

inline void store_le(uint8_t *ptr, uint32_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) ptr[i] = uint8_t(value >> (8 * i));
}

inline std::optional<PackedMatrix> pack(
    const uint8_t *source, std::size_t source_bytes, unsigned rows,
    unsigned blocks_per_row, double minimum_savings = 0.05) {
    if (!source || !rows || !blocks_per_row ||
        !(minimum_savings >= 0 && minimum_savings < 1) ||
        source_bytes % block_bytes ||
        source_bytes / block_bytes / rows != blocks_per_row ||
        source_bytes / block_bytes % rows) {
        throw std::invalid_argument("invalid IQ2_S matrix");
    }
    const uint64_t blocks = uint64_t(rows) * blocks_per_row;
    const unsigned tiles_per_row = 1 + (blocks_per_row - 1) / tile_blocks;
    const uint64_t tiles = uint64_t(rows) * tiles_per_row;
    if (tiles > std::numeric_limits<uint32_t>::max() ||
        tiles >= std::numeric_limits<std::size_t>::max() / sizeof(uint32_t)) {
        return std::nullopt;
    }
    PackedMatrix result{{}, rows, blocks_per_row, tiles_per_row, {}, {}};
    // Learn one modal byte per plane. A small regular sample bounds startup
    // work. The final storage gate counts the entire encoded matrix.
    std::array<std::array<uint32_t, 256>, block_bytes> histogram{};
    std::array<uint8_t, block_bytes> anchor{};
    const uint64_t step = 1 + (blocks - 1) / 65536;
    for (uint64_t i = 0; i < blocks; i += step) {
        for (unsigned j = 0; j < block_bytes; ++j) ++histogram[j][source[i * block_bytes + j]];
    }
    for (unsigned j = 0; j < block_bytes; ++j) {
        anchor[j] = uint8_t(std::max_element(histogram[j].begin(), histogram[j].end()) - histogram[j].begin());
    }
    // Estimate a sparse plane's actual layout cost, including addresses and
    // alignment, with evenly distributed whole tiles.
    int64_t gain[block_bytes]{};
    const uint64_t tile_step = 1 + (tiles - 1) / 2048;
    for (uint64_t t = 0; t < tiles; t += tile_step) {
        const uint64_t row = t / tiles_per_row;
        const unsigned block = unsigned(t % tiles_per_row) * tile_blocks;
        const unsigned count = std::min(tile_blocks, blocks_per_row - block);
        const uint8_t *data = source + block_bytes * (row * blocks_per_row + block);
        for (unsigned j = 0; j < block_bytes; ++j) {
            unsigned other = 0;
            for (unsigned i = 0; i < count; ++i) other += data[i * block_bytes + j] != anchor[j];
            gain[j] += int64_t(align4(count)) - int64_t(2 + 4 + align4(other));
        }
    }
    for (unsigned j = 0; j < block_bytes; ++j) {
        if (gain[j] > 0) {
            result.layout.fill[j] = anchor[j];
            result.layout.index[j] = uint8_t(sparse_flag | result.layout.sparse++);
        } else {
            result.layout.index[j] = uint8_t(result.layout.dense++);
        }
    }
    if (!result.layout.sparse) return std::nullopt;

    const long double budget = static_cast<long double>(source_bytes) * (1 - minimum_savings);
    const std::size_t fixed = sizeof(Layout) + sizeof(unsigned) * 3 +
        std::size_t(tiles) * sizeof(uint32_t);
    if (fixed >= budget) return std::nullopt;
    result.offsets.reserve(std::size_t(tiles));
    // Worst case per tile is 82*(2 offset bytes + 4 bitmap bytes + 32 bytes)
    // plus alignment. uint16_t addresses are ample.
    std::array<uint8_t, 3200> scratch{};
    for (uint64_t t = 0; t < tiles; ++t) {
        const uint64_t row = t / tiles_per_row;
        const unsigned block = unsigned(t % tiles_per_row) * tile_blocks;
        const unsigned count = std::min(tile_blocks, blocks_per_row - block);
        const uint8_t *data = source + block_bytes * (row * blocks_per_row + block);
        const unsigned header = align4(2 * result.layout.sparse);
        const unsigned pitch = align4(count);
        unsigned end = header + result.layout.dense * pitch;
        scratch.fill(0);
        for (unsigned j = 0; j < block_bytes; ++j) {
            const unsigned index = result.layout.index[j];
            if (index < sparse_flag) {
                uint8_t *dest = scratch.data() + header + pitch * index;
                for (unsigned i = 0; i < count; ++i) dest[i] = data[i * block_bytes + j];
                continue;
            }
            store_le(scratch.data() + 2 * (index - sparse_flag), end, 2);
            uint32_t mask = 0;
            unsigned literals = 0;
            for (unsigned i = 0; i < count; ++i) {
                const uint8_t v = data[i * block_bytes + j];
                if (v != anchor[j]) {
                    mask |= uint32_t(1) << i;
                    scratch[end + 4 + literals++] = v;
                }
            }
            store_le(scratch.data() + end, mask, 4);
            end += 4 + align4(literals);
        }
        const auto start = result.payload.size();
        if (start > std::numeric_limits<uint32_t>::max() - end / 4 ||
            static_cast<long double>(fixed) + static_cast<long double>(start) * 4 + end > budget) {
            return std::nullopt;
        }
        result.offsets.push_back(uint32_t(start));
        result.payload.resize(start + end / 4);
        std::memcpy(result.payload.data() + start, scratch.data(), end);
    }
    if (result.storage_bytes() >= source_bytes) return std::nullopt;
    return result;
}

// CPU reference used to check every canonical byte before a packed upload.
// This accepts matrices returned by pack(), not externally serialized input.
inline std::vector<uint8_t> unpack(const PackedMatrix &packed) {
    std::vector<uint8_t> answer(std::size_t(packed.rows) * packed.blocks_per_row * block_bytes);
    const unsigned header = align4(2 * packed.layout.sparse);
    for (std::size_t t = 0; t < packed.offsets.size(); ++t) {
        const std::size_t row = t / packed.tiles_per_row;
        const unsigned block = unsigned(t % packed.tiles_per_row) * tile_blocks;
        const unsigned count = std::min(tile_blocks, packed.blocks_per_row - block);
        const uint8_t *tile = reinterpret_cast<const uint8_t *>(packed.payload.data() + packed.offsets[t]);
        uint8_t *dest = answer.data() + block_bytes * (row * packed.blocks_per_row + block);
        for (unsigned j = 0; j < block_bytes; ++j) {
            const unsigned index = packed.layout.index[j];
            if (index < sparse_flag) {
                for (unsigned i = 0; i < count; ++i)
                    dest[i * block_bytes + j] = tile[header + index * align4(count) + i];
                continue;
            }
            const uint8_t *field = tile + load_le(tile + 2 * (index - sparse_flag), 2);
            const uint32_t mask = load_le(field, 4);
            unsigned literal = 0;
            for (unsigned i = 0; i < count; ++i)
                dest[i * block_bytes + j] = (mask & (uint32_t(1) << i)) ?
                    field[4 + literal++] : packed.layout.fill[j];
        }
    }
    return answer;
}

} // namespace muse_iq2_pack
