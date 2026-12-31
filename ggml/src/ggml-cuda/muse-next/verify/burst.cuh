#pragma once

#include "kernel.cuh"
#include "muse-38kn-burst.h"
#include "muse-38kn.h"
#include <cstdio>
#include <unordered_map>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
#define MUSE_38KN_BURST_GRAPH
#include "renew.cuh"

namespace muse38kn_burst {

struct gate {
    unsigned run;
    unsigned second_executed;
    int first_skipped;
    int next_offset;
    int bonus;
    muse38kn_rounds::table * history;
    int32_t winners[rows];
};

static __global__ void reduce_stage(const float * scores, std::size_t stride, int offset, const gate * control,
                                    muse_verify::winner * partial) {
    using namespace muse_verify;
    if (offset && !control->run) return;
    __shared__ winner warps[threads / 32];
    const int tile = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int begin = tile * entries_per_block;
    const int end = min(vocabulary, begin + entries_per_block);
    winner best{0.f, -1, 0, 0};
    for (int id = begin + lane; id < end; id += threads) {
        const float score = scores[std::size_t(row)*stride + id];
        if (isfinite(score)) best = merge(best, {score, id, 0, 0});
        else best.invalid = 1;
    }
    best = warp_winner(best);
    if ((lane % 32) == 0) warps[lane / 32] = best;
    __syncthreads();
    if (lane < 32) {
        winner result{0.f, -1, 0, 0};
        if (lane < threads / 32) result = warps[lane];
        result = warp_winner(result);
        if (lane == 0) partial[row * partitions + tile] = result;
    }
}

static __global__ void decide(const muse_verify::winner * partial, choices choice, gate * result,
                              muse38kn_rounds::table * history = nullptr) {
    const int row = threadIdx.x;
    const bool rejected_earlier = choice.offset && !result->run;
    bool reject = false;
    bool match = false;
    int winner_id = -1;
    if (row < rows && !rejected_earlier) {
        muse_verify::winner best{0.f, -1, 0, 0};
        for (int i = 0; i < muse_verify::partitions; ++i) {
            best = muse_verify::merge(best, partial[row * muse_verify::partitions + i]);
        }
        bool strict = best.id >= 0 && !best.invalid && !best.ties;
        for (int i = 0; i < choice.n_suppressed; ++i) {
            if (choice.suppressed[i] == best.id) strict = false;
        }
        const bool replaced = history && row + 1 < rows &&
                (history->result.changed & (1u << (choice.offset / rows)));
        const int expected = replaced ? history->result.inputs[choice.offset + row + 1] : choice.next[row];
        match = strict && best.id == expected;
        reject = strict && !match;
        winner_id = strict ? best.id : -1;
    }
    const unsigned any = __ballot_sync(0xffffffffu, reject);
    const unsigned same = __ballot_sync(0xffffffffu, match);
    const int last = __shfl_sync(0xffffffffu, winner_id, rows - 1);
    constexpr unsigned last_bit = 1u << (rows - 1);
    const bool can_renew = history && same == last_bit - 1 && any == last_bit;
    if (row == 0 && choice.offset + rows < choice.total) {
        const int first_skipped = choice.offset ? result->first_skipped : 0;
        *result = {any || rejected_earlier ? 0u : 1u, 0, first_skipped, choice.offset + rows,
                can_renew ? last : -1, history, {}};
    }
    // The terminal reduction publishes the last winners only. Preserve
    // the gate and skip receipt already submitted by the final graph.
    __syncwarp();
    if (row < rows) result->winners[row] = winner_id;
}

static __global__ void renew_condition(gate * control, float * ingress) {
    if (!control->history || control->first_skipped) return;
    muse38kn_rounds::renew(control->history, ingress, control->next_offset, control->bonus, control->run);
}

static __global__ void set_condition(cudaGraphConditionalHandle handle, const gate * control) {
    cudaGraphSetConditional(handle, control->run);
}

static __global__ void mark_executed(gate * control) {
    control->second_executed = 1;
}

static __global__ void record_skip(gate * control) {
    if (!control->run && !control->first_skipped) control->first_skipped = control->next_offset;
}

// Rebuild the captured DAG inside the conditional body. Attaching CUDA
// attention captures as nested child graphs can fault native WDDM drivers.
inline cudaError_t append_chunk(cudaGraph_t body, cudaGraph_t source, cudaGraphNode_t & prev) {
    std::size_t n = 0;
    auto status = cudaGraphGetNodes(source, nullptr, &n);
    if (status != cudaSuccess || !n) return status;
    if (n > 65536) return cudaErrorInvalidValue;
    std::vector<cudaGraphNode_t> original(n), copy(n), from, to;
    std::vector<cudaGraphNodeType> kinds(n);
    std::vector<bool> root(n, true), tail(n, true);
    std::unordered_map<cudaGraphNode_t, std::size_t> index;
    status = cudaGraphGetNodes(source, original.data(), &n);
    if (status != cudaSuccess) return status;
    for (std::size_t i = 0; i < n; ++i) {
        index.emplace(original[i], i);
        status = cudaGraphNodeGetType(original[i], &kinds[i]);
        if (status != cudaSuccess) return status;
        switch (kinds[i]) {
            case cudaGraphNodeTypeKernel:
            case cudaGraphNodeTypeMemcpy:
            case cudaGraphNodeTypeMemset:
            case cudaGraphNodeTypeEmpty:
                break;
            default:
                return cudaErrorNotSupported;
        }
    }

    std::size_t edges = 0;
    status = cudaGraphGetEdges(source, nullptr, nullptr, nullptr, &edges);
    if (status != cudaSuccess) return status;
    if (edges > 262144) return cudaErrorInvalidValue;
    std::vector<cudaGraphEdgeData> metadata(edges);
    from.resize(edges);
    to.resize(edges);
    if (edges) {
        status = cudaGraphGetEdges(source, from.data(), to.data(), metadata.data(), &edges);
        if (status != cudaSuccess) return status;
    }

    const auto device_ptr = [](const void * p) {
        if (!p) return false;
        cudaPointerAttributes attributes{};
        return cudaPointerGetAttributes(&attributes, p) == cudaSuccess && attributes.type == cudaMemoryTypeDevice;
    };
    for (std::size_t i = 0; i < n; ++i) {
        switch (kinds[i]) {
            case cudaGraphNodeTypeKernel: {
                cudaKernelNodeParams params{};
                status = cudaGraphKernelNodeGetParams(original[i], &params);
                if (status == cudaSuccess) status = cudaGraphAddKernelNode(&copy[i], body, nullptr, 0, &params);
                if (status == cudaSuccess) status = cudaGraphKernelNodeCopyAttributes(copy[i], original[i]);
                break;
            }
            case cudaGraphNodeTypeMemcpy: {
                cudaMemcpy3DParms params{};
                status = cudaGraphMemcpyNodeGetParams(original[i], &params);
                if (status != cudaSuccess) return status;
                if (params.srcArray || params.dstArray || !device_ptr(params.srcPtr.ptr) ||
                        !device_ptr(params.dstPtr.ptr)) return cudaErrorNotSupported;
                status = cudaGraphAddMemcpyNode(&copy[i], body, nullptr, 0, &params);
                break;
            }
            case cudaGraphNodeTypeMemset: {
                cudaMemsetParams params{};
                status = cudaGraphMemsetNodeGetParams(original[i], &params);
                if (status != cudaSuccess) return status;
                if (!device_ptr(params.dst)) return cudaErrorNotSupported;
                status = cudaGraphAddMemsetNode(&copy[i], body, nullptr, 0, &params);
                break;
            }
            case cudaGraphNodeTypeEmpty:
                status = cudaGraphAddEmptyNode(&copy[i], body, nullptr, 0);
                break;
            default:
                return cudaErrorNotSupported;
        }
        if (status != cudaSuccess) return status;
    }
    for (std::size_t j = 0; j < edges; ++j) {
        const auto a = index.find(from[j]);
        const auto b = index.find(to[j]);
        if (a == index.end() || b == index.end()) return cudaErrorInvalidValue;
        tail[a->second] = false;
        root[b->second] = false;
        from[j] = copy[a->second];
        to[j] = copy[b->second];
    }
    if (edges) {
        status = cudaGraphAddDependencies(body, from.data(), to.data(), metadata.data(), edges);
        if (status != cudaSuccess) return status;
    }

    std::vector<cudaGraphNode_t> sinks;
    for (std::size_t i = 0; i < n; ++i) {
        if (prev && root[i]) {
            status = cudaGraphAddDependencies(body, &prev, &copy[i], nullptr, 1);
            if (status != cudaSuccess) return status;
        }
        if (tail[i]) sinks.push_back(copy[i]);
    }
    if (sinks.empty()) return cudaErrorInvalidValue;
    return cudaGraphAddEmptyNode(&prev, body, sinks.data(), sinks.size());
}

class executable {
    cudaGraphExec_t exec = nullptr;

public:
    executable() = default;
    executable(const executable &) = delete;
    executable & operator=(const executable &) = delete;
    ~executable() { reset(); }

    void reset() {
        if (exec) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
    }

    bool construct(const cudaGraph_t * operations, size_t count, gate * data, bool conditional,
                   float * ingress = nullptr) {
        if (exec || !count || !data) return false;
        cudaGraph_t graph{};
        if (cudaGraphCreate(&graph, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cudaGraph_t body = graph;
        cudaGraphNode_t branch{};
        cudaError_t status = cudaSuccess;
        if (conditional) {
            cudaGraphConditionalHandle handle{};
            status = cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault);
            cudaGraphNode_t renewal{};
            if (status == cudaSuccess && ingress) {
                void * args[]{&data, &ingress};
                cudaKernelNodeParams params{};
                params.func = reinterpret_cast<void *>(renew_condition);
                params.gridDim = dim3(1);
                params.blockDim = dim3(256);
                params.kernelParams = args;
                status = cudaGraphAddKernelNode(&renewal, graph, nullptr, 0, &params);
            }
            if (status == cudaSuccess) {
                void * args[]{&handle, &data};
                cudaKernelNodeParams ctrl{};
                ctrl.func = reinterpret_cast<void *>(set_condition);
                ctrl.gridDim = dim3(1);
                ctrl.blockDim = dim3(1);
                ctrl.kernelParams = args;
                cudaGraphNode_t pred{};
                status = cudaGraphAddKernelNode(&pred, graph, renewal ? &renewal : nullptr, renewal ? 1 : 0, &ctrl);
                if (status == cudaSuccess) {
                    cudaGraphNodeParams params{};
                    params.type = cudaGraphNodeTypeConditional;
                    params.conditional.handle = handle;
                    params.conditional.type = cudaGraphCondTypeIf;
                    params.conditional.size = 1;
                    status = cudaGraphAddNode(&branch, graph, &pred, nullptr, 1, &params);
                    if (status == cudaSuccess) body = params.conditional.phGraph_out[0];
                }
            }
        }
        cudaGraphNode_t prev{};
        for (size_t i = 0; status == cudaSuccess && i < count; ++i) {
            status = append_chunk(body, operations[i], prev);
        }
        if (status == cudaSuccess) {
            void * args[]{&data};
            cudaKernelNodeParams marker{};
            marker.func = reinterpret_cast<void *>(mark_executed);
            marker.gridDim = dim3(1);
            marker.blockDim = dim3(1);
            marker.kernelParams = args;
            cudaGraphNode_t done{};
            status = cudaGraphAddKernelNode(&done, body, prev ? &prev : nullptr, prev ? 1 : 0, &marker);
        }
        if (status == cudaSuccess && conditional) {
            void * args[]{&data};
            cudaKernelNodeParams skip{};
            skip.func = reinterpret_cast<void *>(record_skip);
            skip.gridDim = dim3(1);
            skip.blockDim = dim3(1);
            skip.kernelParams = args;
            cudaGraphNode_t completed{};
            status = cudaGraphAddKernelNode(&completed, graph, &branch, 1, &skip);
        }
        if (status == cudaSuccess) status = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        cudaGraphDestroy(graph);
        if (status != cudaSuccess) {
            if (muse38kn::validate()) {
                std::fprintf(stderr, "Muse 38k-next copy graph composition fell back: %s\n", cudaGetErrorString(status));
            }
            reset();
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool launch(cudaStream_t stream) const {
        if (!exec) return false;
        if (cudaGraphLaunch(exec, stream) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    }
};

struct graph_cache {
    executable program;
    std::vector<cudaGraph_t> chunks;
    gate * capture_for = nullptr;
    float * capture_ingress = nullptr;
    bool failed = false;
    bool attempted = false;

    void clear() {
        program.reset();
        for (auto chunk : chunks) if (chunk) cudaGraphDestroy(chunk);
        chunks.clear();
        capture_for = nullptr;
        capture_ingress = nullptr;
        failed = attempted = false;
    }

    ~graph_cache() { clear(); }

    bool retain(cudaGraph_t graph) {
        if (!capture_for || failed) return false;
        chunks.push_back(graph);
        return true;
    }

    bool launch(gate * buffer, size_t count, cudaStream_t stream, float * ingress = nullptr) {
        if (!buffer || buffer != capture_for || (capture_ingress && ingress != capture_ingress) ||
                failed || count != chunks.size()) return false;
        if (!attempted) {
            attempted = true;
            failed = !program.construct(chunks.data(), chunks.size(), buffer, muse38kn::enabled(36), capture_ingress);
            for (auto chunk : chunks) if (chunk) cudaGraphDestroy(chunk);
            // Keep the number of parent chunks for validation on later replays.
            for (auto & chunk : chunks) chunk = nullptr;
        }
        return !failed && program.launch(stream);
    }
};

} // namespace muse38kn_burst
#endif
