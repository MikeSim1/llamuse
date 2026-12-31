#pragma once

#include "muse-38j-tree-core.h"
#include "../muse-38kn.h"

#include <cuda/atomic>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

namespace muse38j_tree_cuda {

constexpr int compact_stride = muse38j_pool::marker_offset + 1;
constexpr int threads = 128;

struct packet {
    muse38j_tree::settings options;
    int stride;
    int shape_count;
    ggml_muse_38j_tree_shape shapes[GGML_MUSE_38J_MAX_SHAPES];
    unsigned completion_count;
};

static __global__ void construct(const packet * input, const float * lattice,
        ggml_muse_38j_tree_result * trees, muse38j_tree::scratch * workspaces) {
    const int index = int(blockIdx.x);
    if (index >= (input->shape_count ? input->shape_count : 1)) return;
    auto * out = trees + index;
    auto * work = workspaces + index;
    const auto & options = input->options;
    const int rows = input->shape_count ? input->shapes[index].rows : options.rows;
    const int leaf_cap = input->shape_count ? input->shapes[index].leaf_cap : options.leaf_cap;
    const int lane = int(threadIdx.x);
    __shared__ int best[threads];
    __shared__ bool expanded;
    __shared__ int width;
    __shared__ int invalid;

    if (lane == 0) {
        muse38j_tree::begin(options, *out, *work);
        width = muse38j_tree::layout_width(lattice, input->stride);
        invalid = 0;
    }
    __syncthreads();
    if (lane > 0 && lane < options.lattice_rows &&
        !muse38j_tree::valid_row(options, lattice, compact_stride, width, lane)) {
        atomicOr(&invalid, 1);
    }
    __syncthreads();
    if (invalid) return;
    for (int r = 1; r < rows; ++r) {
        if (lane == 0) expanded = muse38j_tree::expand(options, lattice, compact_stride, width, r - 1, *out, *work);
        __syncthreads();
        if (!expanded) return;
        int candidate = -1;
        for (int j = lane; j < work->count; j += threads) {
            if (muse38j_tree::selectable(leaf_cap, *out, *work, j) &&
                muse38j_tree::better(*work, j, candidate)) candidate = j;
        }
        best[lane] = candidate;
        __syncthreads();
        for (int half = threads / 2; half > 0; half /= 2) {
            if (lane < half && muse38j_tree::better(*work, best[lane + half], best[lane])) {
                best[lane] = best[lane + half];
            }
            __syncthreads();
        }
        const int winner = best[0];
        // All lanes must read the winner before the next iteration overwrites best.
        __syncthreads();
        if (winner < 0) return;
        if (lane == 0) muse38j_tree::select(*out, *work, r, winner);
        __syncthreads();
    }
    if (lane == 0) out->rows = rows;
}

static __device__ void choose_result(const packet * input, const ggml_muse_38j_tree_result * trees,
        ggml_muse_38j_tree_result * winner) {
    if (!input->shape_count) {
        *winner = trees[0];
        return;
    }
    int selected = -1;
    double best_rate = -1;
    for (int i = 0; i < input->shape_count; ++i) {
        if (!trees[i].rows) continue;
        const double rate = muse38j_tree::rate(input->shapes[i], trees[i]);
        if (rate > best_rate) {
            selected = i;
            best_rate = rate;
        }
    }
    if (selected < 0) {
        winner->rows = 0;
        return;
    }
    *winner = trees[selected];
    winner->shape_index = selected;
}

static __global__ void choose(const packet * input, const ggml_muse_38j_tree_result * trees,
        ggml_muse_38j_tree_result * winner) {
    choose_result(input, trees, winner);
}

constexpr int fused_threads = 32;

static __device__ int best_edge(const muse38j_tree::scratch & work, int first, int last, int lane) {
    int best = -1;
    for (int i = first + lane; i < last; i += 32) {
        if (work.options[i].mass > 0 && muse38j_tree::better(work, i, best)) best = i;
    }
    for (int offset = 16; offset; offset /= 2) {
        const int other = __shfl_down_sync(0xffffffffu, best, offset);
        if (lane + offset < 32 && muse38j_tree::better(work, other, best)) best = other;
    }
    return best;
}

static __device__ void build_fused(const packet * input, const float * lattice, int index,
        ggml_muse_38j_tree_result & out, muse38j_tree::scratch & work) {
    const auto & options = input->options;
    const int rows = input->shape_count ? input->shapes[index].rows : options.rows;
    const int leaf_cap = input->shape_count ? input->shapes[index].leaf_cap : options.leaf_cap;
    const int tid = int(threadIdx.x);
    __shared__ int first[muse38j_tree::max_rows], last[muse38j_tree::max_rows];
    __shared__ int best[muse38j_tree::max_rows];
    __shared__ int width, invalid, winner, previous_parent;
    __shared__ bool expanded;
    if (tid == 0) {
        muse38j_tree::begin(options, out, work);
        width = muse38j_tree::layout_width(lattice, input->stride);
        invalid = 0;
        previous_parent = -1;
    }
    __syncthreads();
    if (tid > 0 && tid < options.lattice_rows &&
        !muse38j_tree::valid_row(options, lattice, compact_stride, width, tid)) {
        atomicOr(&invalid, 1);
    }
    __syncthreads();
    if (invalid) return;

    for (int row = 1; row < rows; ++row) {
        const int parent = row - 1;
        if (tid == 0) {
            first[parent] = work.count;
            expanded = muse38j_tree::expand(options, lattice, compact_stride, width, parent, out, work, best + parent);
            last[parent] = work.count;
        }
        __syncthreads();
        if (!expanded) return;

        // Expansion scored the new parent. Only the previous winner's entry is stale.
        if (previous_parent >= 0) {
            const int edge = best_edge(work, first[previous_parent], last[previous_parent], tid);
            if (tid == 0) best[previous_parent] = edge;
        }
        __syncthreads();

        if (tid == 0) {
            winner = -1;
            for (int p = 0; p <= parent; ++p) {
                if (best[p] >= 0 && muse38j_tree::selectable(leaf_cap, out, work, best[p]) &&
                        muse38j_tree::better(work, best[p], winner)) {
                    winner = best[p];
                }
            }
            if (winner >= 0) {
                previous_parent = work.options[winner].parent;
                muse38j_tree::select(out, work, row, winner);
            }
        }
        __syncthreads();
        if (winner < 0) return;
    }
    if (tid == 0) out.rows = rows;
}

static __global__ void construct_fused(packet * input, const float * lattice,
        ggml_muse_38j_tree_result * trees, muse38j_tree::scratch * workspaces,
        ggml_muse_38j_tree_result * winner) {
    const int index = int(blockIdx.x);
    const int shapes = input->shape_count ? input->shape_count : 1;
    if (index >= shapes) return;
    auto * out = shapes == 1 ? winner : trees + index;
    build_fused(input, lattice, index, *out, workspaces[index]);
    if (threadIdx.x != 0) return;
    if (shapes == 1) {
        if (input->shape_count && out->rows) out->shape_index = index;
        return;
    }

    // The graph uploads a zero counter each round. The last release publishes
    // all shape results, so it can select a winner in this launch.
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> done(input->completion_count);
    if (done.fetch_add(1, cuda::memory_order_acq_rel) == unsigned(shapes - 1)) {
        choose_result(input, trees, winner);
    }
}

struct resources {
    packet * host_input = nullptr;
    packet * device_input = nullptr;
    ggml_muse_38j_tree_result * host_result = nullptr;
    ggml_muse_38j_tree_result * device_result = nullptr;
    ggml_muse_38j_tree_result * device_trees = nullptr;
    muse38j_tree::scratch * device_work = nullptr;
    float * device_lattice = nullptr;
    float * host_lattice = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t captured_stream = nullptr;
    cudaEvent_t captured = nullptr;
    cudaGraphExec_t exec = nullptr;
    const void * owner = nullptr;
    int row_stride = 0;
    int source_stride = 0;
    int lattice_rows = 0;
    bool current = false;
    bool unavailable = false;
    bool fused_graph = false;
    unsigned logged_sources = 0;
    bool logged_validation = false;

    bool construct_graph(bool fused) {
        cudaGraph_t graph = nullptr;
        if (cudaGraphCreate(&graph, 0) != cudaSuccess) return false;
        cudaGraphNode_t upload = nullptr, build = nullptr, pick = nullptr, download = nullptr;
        void * build_args[] = {&device_input, &device_lattice, &device_trees, &device_work, &device_result};
        cudaKernelNodeParams build_params{};
        build_params.func = fused ? reinterpret_cast<void *>(construct_fused) : reinterpret_cast<void *>(construct);
        build_params.gridDim = dim3(GGML_MUSE_38J_MAX_SHAPES);
        build_params.blockDim = dim3(fused ? fused_threads : threads);
        build_params.kernelParams = build_args;
        void * choose_args[] = {&device_input, &device_trees, &device_result};
        cudaKernelNodeParams choose_params{};
        choose_params.func = reinterpret_cast<void *>(choose);
        choose_params.gridDim = dim3(1);
        choose_params.blockDim = dim3(1);
        choose_params.kernelParams = choose_args;
        const bool ok =
            cudaGraphAddMemcpyNode1D(&upload, graph, nullptr, 0, device_input, host_input,
                sizeof(packet), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaGraphAddKernelNode(&build, graph, &upload, 1, &build_params) == cudaSuccess &&
            (fused || cudaGraphAddKernelNode(&pick, graph, &build, 1, &choose_params) == cudaSuccess) &&
            cudaGraphAddMemcpyNode1D(&download, graph, fused ? &build : &pick, 1, host_result, device_result,
                sizeof(*host_result), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
        (void)cudaGraphDestroy(graph);
        if (ok) fused_graph = fused;
        return ok;
    }

    bool allocate(bool use_fused = muse38kn::enabled(17)) {
        if (exec) return true;
        if (unavailable) return false;
        constexpr size_t lattice_bytes = compact_stride * muse38j_tree::max_rows * sizeof(float);
        bool ok =
            cudaMallocHost(reinterpret_cast<void **>(&host_input), sizeof(*host_input)) == cudaSuccess &&
            cudaMallocHost(reinterpret_cast<void **>(&host_result), sizeof(*host_result)) == cudaSuccess &&
            cudaMallocHost(reinterpret_cast<void **>(&host_lattice), lattice_bytes) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void **>(&device_input), sizeof(*device_input)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void **>(&device_result), sizeof(*device_result)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void **>(&device_trees), GGML_MUSE_38J_MAX_SHAPES * sizeof(*device_trees)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void **>(&device_work), GGML_MUSE_38J_MAX_SHAPES * sizeof(*device_work)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void **>(&device_lattice), lattice_bytes) == cudaSuccess &&
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&captured, cudaEventDisableTiming) == cudaSuccess;
        if (ok) {
            if (use_fused) {
                if (!construct_graph(true)) (void)cudaGetLastError();
            }
            ok = exec || construct_graph(false);
        }
        if (!ok) {
            (void)cudaGetLastError();
            release();
            unavailable = true;
        }
        return ok;
    }

    void release() {
        if (captured) {
            (void)cudaEventSynchronize(captured);
            (void)cudaEventDestroy(captured);
            captured = nullptr;
        }
        if (stream) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (exec) { (void)cudaGraphExecDestroy(exec); exec = nullptr; }
        if (device_lattice) { (void)cudaFree(device_lattice); device_lattice = nullptr; }
        if (device_trees) { (void)cudaFree(device_trees); device_trees = nullptr; }
        if (device_work) { (void)cudaFree(device_work); device_work = nullptr; }
        if (device_result) { (void)cudaFree(device_result); device_result = nullptr; }
        if (device_input) { (void)cudaFree(device_input); device_input = nullptr; }
        if (host_lattice) { (void)cudaFreeHost(host_lattice); host_lattice = nullptr; }
        if (host_result) { (void)cudaFreeHost(host_result); host_result = nullptr; }
        if (host_input) { (void)cudaFreeHost(host_input); host_input = nullptr; }
    }

    ~resources() {
        if (!exec) return;
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(0) != cudaSuccess) return;
        release();
        (void)cudaSetDevice(previous);
    }
};

} // namespace muse38j_tree_cuda
