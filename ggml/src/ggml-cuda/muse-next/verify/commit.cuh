#pragma once
#include "kernel.cuh"

namespace muse_verify {

struct commit_policy {
    int32_t suppressed[max_suppressed];
    int n_suppressed;
};

struct commit_rows {
    uint4 * data;
    uint32_t stride;
    uint8_t cache;
};

struct commit_layout {
    commit_rows tensors[max_cache_tensors];
    uint32_t slots[2][max_rows];
    uint32_t n_tensors;
};
static_assert(sizeof(commit_layout) <= 4096);

inline constexpr int64_t max_mapped_rows = 1048576;

inline bool mapped_rows_fit(const void * backing, size_t bytes, const void * data, size_t pitch, int64_t rows) {
    if (!backing || !data || !pitch || rows < 1 || rows > max_mapped_rows) return false;
    const auto base = reinterpret_cast<uintptr_t>(backing);
    const auto start = reinterpret_cast<uintptr_t>(data);
    if (start < base || start - base >= bytes) return false;
    // Compare before multiplying so malformed sizes cannot wrap the end address.
    return pitch <= (bytes - (start - base)) / size_t(rows);
}

template<class Tree>
static __device__ inline int matching_child(const Tree & tree, int width, int row, int token) {
    for (int candidate = row + 1; candidate < width; ++candidate) {
        if (tree.parent[candidate] == row && tree.token[candidate] == token) {
            return candidate;
        }
    }
    return -1;
}

template<int parts_per_row, class DeviceTree>
static __device__ commit_receipt select_commit_path(const tree & host_tree, const DeviceTree * device_tree,
                                                    const commit_policy & policy, const winner * partial) {
    commit_receipt result{};
    int row = 0;
    while (row >= 0 && result.size < max_path) {
        winner best{0.f, -1, 0, 0};
        for (int partition = 0; partition < parts_per_row; ++partition) {
            best = merge(best, partial[row*parts_per_row + partition]);
        }
        bool allowed = best.id >= 0 && !best.invalid && !best.ties;
        for (int i = 0; i < policy.n_suppressed; ++i) {
            if (best.id == policy.suppressed[i]) {
                allowed = false;
                break;
            }
        }
        if (!allowed) return {};
        result.row[result.size++] = uint8_t(row);
        result.next_token = best.id;
        row = device_tree
            ? matching_child(*device_tree, host_tree.size, row, best.id)
            : matching_child(host_tree, host_tree.size, row, best.id);
    }
    if (row >= 0) return {};
    result.committed = !host_tree.shadow_commit;
    return result;
}

template<class DeviceTree>
static __global__ void walk_commit(tree host_tree, const DeviceTree * device_tree, commit_policy policy,
                                   const winner * partial, commit_receipt * dst) {
    if (threadIdx.x == 0) {
        *dst = select_commit_path<partitions>(host_tree, device_tree, policy, partial);
    }
}

static __device__ __forceinline__ void compact_tensor_rows(const commit_rows & rows, const uint32_t * slots,
                                                            const uint8_t * path, int path_size,
                                                            uint32_t lane, uint32_t lane_step) {
    // Keep ascending path order so a destination cannot clobber an unread source.
    for (uint32_t word = lane; word < rows.stride; word += lane_step) {
        for (int i = 1; i < path_size; ++i) {
            const int source = path[i];
            if (source != i) {
                rows.data[size_t(slots[i])*rows.stride + word] = rows.data[size_t(slots[source])*rows.stride + word];
            }
        }
    }
}

static __global__ void commit_selected_rows(commit_layout layout, const commit_receipt * path) {
    if (!path->committed) return;
    const auto & rows = layout.tensors[blockIdx.x];
    compact_tensor_rows(rows, layout.slots[rows.cache], path->row, path->size, threadIdx.x, blockDim.x);
}


constexpr int commit_warp_size = 32;
constexpr int commit_warps = 4;
constexpr int commit_block_size = commit_warp_size * commit_warps;

inline int multilayer_commit_blocks(int width, uint32_t tensors, int sm_count, bool shadow) {
    if (shadow || width < 2 || width > max_path || tensors < 2 * commit_warps ||
            tensors > max_cache_tensors || sm_count <= 0) return 0;
    const int groups = (int(tensors) + commit_warps - 1) / commit_warps;
    return groups < sm_count ? groups : sm_count;
}

#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12 && \
        !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define MUSE38KN_COMMIT_GRID_CONSTANT __grid_constant__
#else
#define MUSE38KN_COMMIT_GRID_CONSTANT
#endif

template<class DeviceTree>
static __global__ void walk_commit_multilayer(const MUSE38KN_COMMIT_GRID_CONSTANT tree host_tree, const DeviceTree * device_tree,
                                              const MUSE38KN_COMMIT_GRID_CONSTANT commit_policy policy, const winner * partial,
                                              const MUSE38KN_COMMIT_GRID_CONSTANT commit_layout layout, commit_receipt * dst) {
    __shared__ winner best_per_row[max_path];
    __shared__ uint8_t selected[max_path];
    __shared__ int committed_size;
    const int warp = threadIdx.x / commit_warp_size;
    const int lane = threadIdx.x % commit_warp_size;

    // Reduce and walk independently per block to avoid a grid-wide barrier.
    for (int row = warp; row < host_tree.size; row += commit_warps) {
        winner best{0.f, -1, 0, 0};
        for (int part = lane; part < partitions; part += commit_warp_size) {
            best = merge(best, partial[row*partitions + part]);
        }
        best = warp_winner(best);
        if (lane == 0) best_per_row[row] = best;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const auto result = select_commit_path<1>(host_tree, device_tree, policy, best_per_row);
        committed_size = result.committed ? result.size : 0;
        for (int i = 1; i < committed_size; ++i) selected[i] = result.row[i];
        if (blockIdx.x == 0) *dst = result;
    }
    __syncthreads();

    if (committed_size < 2) return;
    // Each warp owns one K or V tensor per grid-stride iteration.
    for (uint32_t tensor = blockIdx.x*commit_warps + warp;
            tensor < layout.n_tensors; tensor += gridDim.x*commit_warps) {
        const auto & rows = layout.tensors[tensor];
        compact_tensor_rows(rows, layout.slots[rows.cache], selected, committed_size, lane, commit_warp_size);
    }
}

#undef MUSE38KN_COMMIT_GRID_CONSTANT

} // namespace muse_verify
