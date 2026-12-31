#pragma once
#include "head-route.cuh"
#include <atomic>
#include <cstring>
#include "commit-backend.cuh"
#include "../../../muse-38kn.h"
#include "recycle.cuh"

namespace muse_verify {
struct device_resources {
    winner * partitions_cuda=nullptr;
    winner * head_tiles_cuda=nullptr;
    answer_path * answer_cuda=nullptr;
    answer_path * answer_host=nullptr;
    commit_receipt * commit_cuda=nullptr;
    commit_receipt * commit_host=nullptr;
    muse_recycle::top_row * recycle_cuda=nullptr;
    muse_recycle::top_row * recycle_host=nullptr;
    cudaEvent_t complete=nullptr;

    bool allocate() {
        if (complete) return true;
        const bool ok=
            cudaMalloc(reinterpret_cast<void **>(&partitions_cuda),sizeof(winner)*partitions*max_rows)==cudaSuccess &&
            cudaMalloc(reinterpret_cast<void **>(&answer_cuda),sizeof(answer_path))==cudaSuccess &&
            cudaMallocHost(reinterpret_cast<void **>(&answer_host),sizeof(answer_path))==cudaSuccess &&
            cudaEventCreateWithFlags(&complete,cudaEventDisableTiming)==cudaSuccess;
        if (!ok) {
            (void)cudaGetLastError();
            release();
        }
        return ok;
    }
    bool allocate_head() {
        if (head_tiles_cuda) return true;
        if (cudaMalloc(reinterpret_cast<void **>(&head_tiles_cuda),
                sizeof(winner)*head_tiles*head_max_cols) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    }
    bool allocate_commit() {
        if (commit_cuda && commit_host) return true;
        if (!commit_cuda && cudaMalloc(reinterpret_cast<void **>(&commit_cuda), sizeof(commit_receipt)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaMallocHost(reinterpret_cast<void **>(&commit_host), sizeof(commit_receipt)) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    }
    bool allocate_recycle() {
        if (recycle_cuda && recycle_host) return true;
        if (!recycle_cuda && cudaMalloc(reinterpret_cast<void **>(&recycle_cuda),
                sizeof(*recycle_cuda)*(muse_recycle::scratch_rows(max_rows) + max_rows)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaMallocHost(reinterpret_cast<void **>(&recycle_host), sizeof(*recycle_host)*max_rows) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    }
    void release() {
        if (!partitions_cuda && !answer_cuda && !answer_host && !complete) return;
        int old;
        if (cudaGetDevice(&old)!=cudaSuccess || cudaSetDevice(0)!=cudaSuccess) return;
        if (complete) {
            (void)cudaEventSynchronize(complete);
            (void)cudaEventDestroy(complete);
            complete=nullptr;
        }
        if (recycle_host) { (void)cudaFreeHost(recycle_host); recycle_host=nullptr; }
        if (recycle_cuda) { (void)cudaFree(recycle_cuda); recycle_cuda=nullptr; }
        if (commit_host) { (void)cudaFreeHost(commit_host); commit_host=nullptr; }
        if (commit_cuda) { (void)cudaFree(commit_cuda); commit_cuda=nullptr; }
        if (answer_host) { (void)cudaFreeHost(answer_host); answer_host=nullptr; }
        if (answer_cuda) { (void)cudaFree(answer_cuda); answer_cuda=nullptr; }
        if (head_tiles_cuda) { (void)cudaFree(head_tiles_cuda); head_tiles_cuda=nullptr; }
        if (partitions_cuda) { (void)cudaFree(partitions_cuda); partitions_cuda=nullptr; }
        (void)cudaSetDevice(old);
    }
    ~device_resources() { release(); }
};
struct slot {
    device_resources memory;
    tree plan;
    uint64_t serial=0;
    const ggml_tensor * head_output=nullptr;
    const void * head_data=nullptr;
    cudaStream_t head_stream=nullptr;
    bool head_queued=false;
    bool armed=false;
    bool submitted=false;
    bool ambiguous=false;
    bool logged=false;
    bool compact_receipt=false;
    bool recycled=false;
};
inline thread_local slot active;

inline uint64_t submit_plan(const tree * plan) {
    if (!plan || !valid_tree(*plan) || active.armed) return 0;
    if (active.submitted || active.head_queued) {
        const auto status = cudaEventQuery(active.memory.complete);
        if (status == cudaErrorNotReady) {
            CUDA_CHECK(cudaEventSynchronize(active.memory.complete));
        } else {
            CUDA_CHECK(status);
        }
    }
    // Process-wide ticket values prevent a read on another scheduler thread
    // from matching its own older result at the same local round number.
    static std::atomic<uint64_t> tickets{0};
    do {
        active.serial=tickets.fetch_add(1,std::memory_order_relaxed)+1;
    } while (!active.serial);
    active.plan=*plan;
    active.head_output=nullptr;
    active.head_data=nullptr;
    active.head_stream=nullptr;
    active.head_queued=false;
    active.submitted=active.ambiguous=false;
    active.compact_receipt=active.recycled=false;
    active.armed=true;
    return active.serial;
}
inline void stop(uint64_t serial) {
    if (serial==active.serial) active.armed=false;
}
inline bool read(uint64_t serial,answer * out) {
    if (!out || serial!=active.serial || active.armed || !active.submitted || active.ambiguous) return false;
    const auto status = cudaEventQuery(active.memory.complete);
    if (status == cudaErrorNotReady) {
        CUDA_CHECK(cudaEventSynchronize(active.memory.complete));
    } else {
        CUDA_CHECK(status);
    }
    *out = {};
    if (active.compact_receipt) {
        expand_receipt(active.plan, *active.memory.commit_host, *out);
        if (out->committed) {
            static const bool reported = [] {
                GGML_LOG_INFO("Muse 38j GPU greedy commitment path active\n");
                return true;
            }();
            (void) reported;
        }
    } else {
        static_cast<answer_path &>(*out) = *active.memory.answer_host;
    }
    if (active.recycled) {
        std::memcpy(out->alternatives, active.memory.recycle_host, sizeof(out->alternatives[0])*active.plan.size);
    }
    return true;
}

inline bool queue(ggml_backend_cuda_context & ctx, const ggml_tensor * output, const commit_input * input = nullptr) {
    if (!output || !output->data || output->type!=GGML_TYPE_F32 || output->ne[0]!=vocabulary ||
        output->ne[1]!=active.plan.size || output->ne[2]!=1 || output->ne[3]!=1 ||
        output->nb[0]!=4 || output->nb[1]<vocabulary*4u || output->nb[1]%4 ||
        reinterpret_cast<uintptr_t>(output->data)%4) return false;
    if (active.submitted) { active.ambiguous=true; return false; }
    ggml_cuda_set_device(ctx.device);
    auto stream=ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    if (capture!=cudaStreamCaptureStatusNone || !active.memory.allocate()) return false;
    auto & r=active.memory;
    const auto * scores = static_cast<const float *>(output->data);
    const size_t stride = output->nb[1] / sizeof(float);
    const bool fused_head = active.head_queued && active.head_output == output &&
                            active.head_data == output->data && active.head_stream == stream;

    commit_policy policy{};
    commit_layout layout{};
    const bool device_commit = active.plan.device_commit && prepare_commit(ctx, active.plan, input, policy, layout) &&
                               r.allocate_commit();
    const bool recycle = active.plan.recycle && r.allocate_recycle();
    if (device_commit) {
        if (!fused_head) {
            reduce_logits<true><<<dim3(partitions, active.plan.size), threads, 0, stream>>>(scores, stride, r.partitions_cuda);
            CUDA_CHECK(cudaPeekAtLastError());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const auto * topology = muse38j_tree_cuda::matching_tree(ctx.device, active.plan.size, active.plan.parent, active.plan.token);
#else
        const tree * topology = nullptr;
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int commit_blocks = muse38kn::enabled(35) ? multilayer_commit_blocks(
            active.plan.size, layout.n_tensors, ggml_cuda_info().devices[ctx.device].nsm, active.plan.shadow_commit) : 0;
#else
        const int commit_blocks = 0;
#endif
        if (commit_blocks > 0) {
            walk_commit_multilayer<<<commit_blocks, commit_block_size, 0, stream>>>(
                active.plan, topology, policy, r.partitions_cuda, layout, r.commit_cuda);
            CUDA_CHECK(cudaPeekAtLastError());
            static const bool reported = [] {
                GGML_LOG_INFO("Muse 38k-next persistent multi-layer speculative commit active\n");
                return true;
            }();
            (void) reported;
        } else {
            walk_commit<<<1, 32, 0, stream>>>(active.plan, topology, policy, r.partitions_cuda, r.commit_cuda);
            CUDA_CHECK(cudaPeekAtLastError());
            if (!active.plan.shadow_commit) {
                commit_selected_rows<<<layout.n_tensors, 128, 0, stream>>>(layout, r.commit_cuda);
                CUDA_CHECK(cudaPeekAtLastError());
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(r.commit_host, r.commit_cuda, sizeof(commit_receipt), cudaMemcpyDeviceToHost, stream));
        active.compact_receipt = true;
    } else {
        if (fused_head) {
            walk_tree<<<1, 32, 0, stream>>>(active.plan, r.partitions_cuda, r.answer_cuda);
            CUDA_CHECK(cudaPeekAtLastError());
        } else {
            CUDA_CHECK(launch(scores, stride, active.plan, r.partitions_cuda, r.answer_cuda, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(r.answer_host, r.answer_cuda, sizeof(answer_path), cudaMemcpyDeviceToHost, stream));
    }
    if (recycle) {
        const auto result = r.recycle_cuda + muse_recycle::scratch_rows(max_rows);
        if (fused_head) {
            CUDA_CHECK(recycle_head(scores, stride, r.head_tiles_cuda, active.plan.size, r.recycle_cuda, result, stream));
        } else {
            CUDA_CHECK(muse_recycle::launch(scores, stride, active.plan.size, r.recycle_cuda, result, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(r.recycle_host, result, sizeof(*result)*active.plan.size, cudaMemcpyDeviceToHost, stream));
        active.recycled = true;
    }
    CUDA_CHECK(cudaEventRecord(r.complete,stream));
    if (!active.logged) {
        GGML_LOG_INFO("%s\n", active.plan.compact ?
                "Muse 38g compact greedy verification submitted" :
                "Muse GPU verifier submitted greedy tree verification");
        active.logged=true;
    }
    active.submitted=true;
    return true;
}

inline bool defer_logits_commit(ggml_backend_t backend, const ggml_tensor * output, const commit_input * input) {
    if (!active.armed || active.ambiguous || !active.plan.compact || !backend || !output) return false;
    if (!ggml_backend_is_cuda(backend) || std::strcmp(output->name,"result_output") ||
            !(output->flags&GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(output)) return false;
    auto & ctx=*static_cast<ggml_backend_cuda_context *>(backend->context);
    const auto buffer = output->view_src ? output->view_src->buffer : output->buffer;
    return ctx.device==0 && buffer && buffer->buft==ggml_backend_cuda_buffer_type(0) && queue(ctx,output,input);
}
inline bool defer_logits(ggml_backend_t backend, const ggml_tensor * output) {
    return defer_logits_commit(backend, output, nullptr);
}
inline bool wants_device_commit() {
    return active.armed && active.plan.device_commit;
}
}

void * muse_next_verify_proc(const char * name) {
    if (!std::strcmp(name,"muse_verify_begin")) return reinterpret_cast<void *>(muse_verify::submit_plan);
    if (!std::strcmp(name,"muse_verify_end")) return reinterpret_cast<void *>(muse_verify::stop);
    if (!std::strcmp(name,"muse_verify_get")) return reinterpret_cast<void *>(muse_verify::read);
    if (!std::strcmp(name,"muse_verify_defer_v1")) return reinterpret_cast<void *>(muse_verify::defer_logits);
    if (!std::strcmp(name,"muse_verify_defer_commit_v1")) return reinterpret_cast<void *>(muse_verify::defer_logits_commit);
    if (!std::strcmp(name,"muse_verify_wants_commit_v1")) return reinterpret_cast<void *>(muse_verify::wants_device_commit);
    return nullptr;
}

void muse_next_verify_observe(ggml_backend_cuda_context & ctx,ggml_cgraph * graph) {
    using namespace muse_verify;
    if (!active.armed || active.ambiguous || active.plan.compact || ctx.device!=0) return;
    const ggml_tensor * output=nullptr;
    for (int i=graph->n_nodes-1; i>=0; --i) {
        const auto * t=graph->nodes[i];
        if (std::strcmp(t->name,"result_output") || !(t->flags&GGML_TENSOR_FLAG_OUTPUT)) continue;
        if (output) { active.ambiguous=true; return; }
        output=t;
    }
    (void)queue(ctx,output);
}
