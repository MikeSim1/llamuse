#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace muse38kn::selector {
constexpr int rank = 256;
constexpr unsigned slots = 4096;
constexpr std::size_t alignment = 128;
constexpr std::size_t tag_bytes = slots * sizeof(std::uint32_t);
constexpr std::size_t table_row_bytes = rank * sizeof(float);
constexpr std::size_t table_bytes = slots * table_row_bytes;
constexpr std::size_t cache_bytes = 2 * (tag_bytes + table_bytes);
constexpr std::size_t cache_cutoff = 128 * 1024 * 1024;
constexpr std::size_t mapped_limit = 512 * 1024 * 1024;
constexpr const char * predecessor = "selector_predecessor.weight";
constexpr const char * successor = "selector_successor.weight";
constexpr const char * buffer_symbol = "muse_38kn_selector_cache_type_v1";

inline int table_index(const char * name) {
    if (std::strcmp(name, predecessor) == 0) {
        return 0;
    }
    if (std::strcmp(name, successor) == 0) {
        return 1;
    }
    return -1;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned slot_for(unsigned token) {
    return (token * UINT32_C(0x9e3779b9) >> 20) & (slots - 1);
}

struct cache_view {
    std::uint32_t * tags = nullptr;
    void * rows = nullptr;
    bool mapped = false;
};

inline cache_view make_view(void * memory, int table) {
    if (!memory || table < 0 || table > 1) {
        return {};
    }
    auto * bytes = static_cast<unsigned char *>(memory);
    return {
        reinterpret_cast<std::uint32_t *>(bytes + table * tag_bytes),
        bytes + 2 * tag_bytes + table * table_bytes,
    };
}
} // namespace muse38kn::selector
