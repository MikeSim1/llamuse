#pragma once

#include "dense-attention-policy.h"
#include "dense-refresh-evidence.h"
#include "muse-observe.cuh"
#include <array>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dense_attention {
static thread_local schedule controller;
static thread_local step current;
static std::atomic<uint64_t> refresh_serial{0};
static std::atomic<uint64_t> refresh_revision{0};
static thread_local uint64_t seen_refresh_revision = 0;
static thread_local uint64_t refresh_trial = 0;
static thread_local int refresh_anchor = 0;
static thread_local int refresh_frontier = 0;
static thread_local int64_t refresh_started_us = 0;
static thread_local refresh_round_work refresh_work;

static void record_sparse_execution(int64_t total_rows, int kept_rows) {
    if (refresh_trial && settings().cost_aware && current.sparse() && !muse_lc_reference &&
            total_rows > settings().threshold && kept_rows > 0 && kept_rows < total_rows) {
        ++refresh_work.sparse_ops;
    }
}

static bool capture_refresh() {
    return refresh_trial && current.refresh;
}

static bool sync_refresh_revision() {
    const uint64_t revision = refresh_revision.load(std::memory_order_relaxed);
    if (revision == seen_refresh_revision) return false;
    controller.forget_evidence();
    seen_refresh_revision = revision;
    return true;
}

struct refresh_snapshot {
    float * device = nullptr;
    float * host = nullptr;
    bool attempted = false;
    uint64_t trial = 0;
    uint64_t epoch = 0;
    int pending_pages = 0;
    int pending_frontier = 0;
    int pages = 0;
    int frontier = 0;
    int latest = 0;
    int64_t generated = 0;
    float * incoming() const { return host + (1 - latest)*maximum_pages; }
    const float * previous() const { return host + latest*maximum_pages; }
    float * blended() const { return device + maximum_pages; }
};

struct refresh_counters {
    uint64_t collected = 0;
    uint64_t published = 0;
    uint64_t reused = 0;
    uint64_t fallback = 0;
    uint64_t deferred = 0;
    uint64_t forced = 0;
};
static thread_local refresh_counters refresh_stats;

// This state belongs to a live request and layer. KV files contain neither
// scores nor memory addresses. Missing or incompatible evidence stays dense.
struct bank {
    char * kv = nullptr;
    int * index = nullptr;
    int rows = 0;
    int boundary = 0;
    int pitch = 0;
    const void * v = nullptr;
};
struct layer {
    bank stored;
    bool attempted = false;
    int device = -1;
    cudaStream_t stream = nullptr;
    uint64_t request = 0;
    int pages = 0;
    float * mass = nullptr;
    bool logged = false;
    bool prioritized = false;
    const void * values = nullptr;
    refresh_snapshot refresh;
};
static std::mutex state_mutex;
static std::unordered_map<const void *, layer> layers;

static bool invalidate_layer(layer & e, int first, int count, bool external) {
    if (!count) return false;
    const bool reset_question = external || count < 0 || first < e.stored.boundary;
    const bool had_question = e.request != 0 && e.pages > 0;
    if (reset_question) e.request = 0;
    auto & r = e.refresh;
    const bool reset_refresh = (r.pages > 0 && (reset_question || touches_refresh_frontier(r.frontier, first, count))) ||
            (r.trial && (reset_question || touches_refresh_frontier(r.pending_frontier, first, count)));
    if (reset_refresh) {
        r.pages = 0;
        r.trial = 0;
    }
    return reset_refresh || (reset_question && had_question);
}

static void invalidate(const void * key, int first, int count) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    const auto it = layers.find(key);
    if (it != layers.end() && invalidate_layer(it->second, first, count, false) && settings().adaptive) ++refresh_revision;
}

static void invalidate_external(const void * base, int first, int count) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    bool changed = false;
    for (auto & entry : layers) {
        auto & e = entry.second;
        if (entry.first == base || e.values == base || e.stored.v == base) {
            changed |= invalidate_layer(e, first, count, true);
        }
    }
    if (changed && settings().adaptive) ++refresh_revision;
}

static void release(const void * start, size_t size) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(start);
    const std::lock_guard<std::mutex> lock(state_mutex);
    const auto inside = [=](const void * pointer) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
        return pointer && address >= first && address - first < size;
    };
    for (auto it = layers.begin(); it != layers.end();) {
        if (!inside(it->first)) {
            auto & e = it->second;
            if (inside(e.values)) {
                if (invalidate_layer(e, 0, -1, true)) ++refresh_revision;
                e.values = nullptr;
            }
            ++it;
            continue;
        }
        if (it->second.stored.kv) CUDA_CHECK(cudaFree(it->second.stored.kv));
        CUDA_CHECK(cudaFree(it->second.mass));
        auto & r = it->second.refresh;
        if (r.pages || r.trial) ++refresh_revision;
        if (r.device) CUDA_CHECK(cudaFree(r.device));
        if (r.host) CUDA_CHECK(cudaFreeHost(r.host));
        it = layers.erase(it);
    }
}

struct evidence {
    const float * mass = nullptr;
    int pages = 0;
    bank stored;
};

// Cache only immutable selected history. Logical IDs and mask indices remain
// in the original coordinate system. New pages always read the mapped cache.
static __global__ void index_bank(const int * ids, int * table, int count) {
    const int p = int(blockIdx.x*blockDim.x + threadIdx.x);
    if (p < count) table[ids[p]] = p;
}

static void populate(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int rows,
        int recent, const char * packed, const int * ids) {
    static const int cap = parameter("MUSE_LC_38C_HOT", 0, 0, 65536, page_rows);
    if (!cap || muse_lc_reference) return;
    const auto * k = dst->src[1];
    const int pitch = int(k->nb[1]);
    const int count = std::min(cap, rows - recent);
    if (count < page_rows) return;
    const std::lock_guard<std::mutex> lock(state_mutex);
    auto it = layers.find(k->data);
    if (it == layers.end() || it->second.request != current.request) return;
    layer & owner = it->second;
    bank & b = owner.stored;
    if (!owner.attempted) {
        owner.attempted = true;
        const size_t bytes = 2*size_t(cap)*pitch + maximum_pages*sizeof(int);
        // WDDM can report no headroom even when the bounded allocation
        // fits. If this optional copy fails, leave the mapped path unchanged.
        const auto err = cudaMalloc(&b.kv, bytes);
        if (err == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("Dense attention: page bank unavailable on CUDA%d\n", ctx.device);
            b.kv = nullptr;
            return;
        }
        CUDA_CHECK(err);
        b.index = reinterpret_cast<int *>(b.kv + 2*size_t(cap)*pitch);
        b.pitch = pitch;
        b.v = dst->src[2]->data;
    }
    if (!b.kv || b.boundary || b.pitch != pitch || b.v != dst->src[2]->data) return;
    b.rows = count;
    b.boundary = int(k->ne[1]) - recent;
    const auto stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(b.index, 0xff, maximum_pages*sizeof(int), stream));
    index_bank<<<(count/page_rows+127)/128, 128, 0, stream>>>(ids, b.index, count/page_rows);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy2DAsync(b.kv, size_t(count)*pitch, packed, size_t(rows)*pitch,
                size_t(count)*pitch, 2, cudaMemcpyDeviceToDevice, stream));
    if (settings().trace) GGML_LOG_INFO("Dense attention stored request=%llu layer=%s rows=%d\n",
            (unsigned long long)current.request, k->view_src->name, count);
}

// Raise the *selection* score of an exact source match once per request.
// Attention logits, values and the actual KV rows are left untouched.
static __global__ void prioritize(float * mass, int pages, anchors focus) {
    const int i = threadIdx.x;
    if (i < focus.count && focus.pages[i] < pages) mass[focus.pages[i]] = 1.e20f;
}

static __global__ void blend_refresh(float * out, const float * question, int question_pages,
        const float * refresh, int pages) {
    using reduce = cub::BlockReduce<float, 256>;
    __shared__ typename reduce::TempStorage workspace;
    __shared__ float normalization;
    float sum = 0.0f;
    for (int p = threadIdx.x; p < question_pages; p += blockDim.x) {
        const float value = question[p];
        if (isfinite(value) && value < 1.e19f && value > 0.0f) sum += value;
    }
    sum = reduce(workspace).Sum(sum);
    if (threadIdx.x == 0) normalization = sum > 0.0f ? 0.75f/sum : 0.0f;
    __syncthreads();
    for (int p = threadIdx.x; p < max(pages, question_pages); p += blockDim.x) {
        const float source = p < question_pages && isfinite(question[p]) ? question[p] : 0.0f;
        const float recent = p < pages ? refresh[p] : 0.0f;
        out[p] = source >= 1.e19f ? source : normalization*source + 0.25f*recent;
    }
}

static bool allocate_refresh(refresh_snapshot & r) {
    if (r.attempted) return r.device && r.host;
    r.attempted = true;
    const size_t bytes = 2*maximum_pages*sizeof(float);
    if (cudaMalloc(&r.device, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const auto status = cudaMallocHost(&r.host, bytes);
    if (status != cudaSuccess) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaFree(r.device));
        r.device = nullptr;
        return false;
    }
    return true;
}

static void check_refresh_parity(ggml_backend_cuda_context & ctx, ggml_tensor * dst, refresh_snapshot & r, int pages) {
    if (!validate_refresh()) return;
    static thread_local bool tested = false;
    if (tested) return;
    auto stream = ctx.stream();
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), pages);
    CUDA_CHECK(cudaMemsetAsync(scratch.get(), 0, pages*sizeof(float), stream));
    if (!muse_observe::collect(ctx, dst, scratch.get(), nullptr, nullptr, true)) return;
    std::array<float, maximum_pages> reference;
    CUDA_CHECK(cudaMemcpyAsync(reference.data(), scratch.get(), pages*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float peak = 0.0f;
    for (int p = 0; p < pages; ++p) {
        const float delta = std::abs(reference[p] - r.incoming()[p]);
        GGML_ASSERT(std::isfinite(delta));
        peak = std::max(peak, delta);
    }
    GGML_LOG_INFO("Muse 38j refresh evidence parity pages=%d peak=%.8g\n", pages, double(peak));
    GGML_ASSERT(peak <= 2.e-4f);
    tested = true;
}

static void collect_refresh(ggml_backend_cuda_context & ctx, ggml_tensor * dst, layer & e, bool * handled) {
    auto & r = e.refresh;
    const auto * v = dst->src[2];
    if (!refresh_frontier || refresh_frontier > dst->src[1]->ne[1] || r.trial == refresh_trial ||
            muse_lc_reference || dst->src[0]->ne[1] != current.batch ||
            !v || !v->view_src || v->data != v->view_src->data || v->data != e.values ||
            v->ne[1] != dst->src[1]->ne[1]) return;
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(e.stream, &capture));
    if (capture != cudaStreamCaptureStatusNone || !allocate_refresh(r)) return;
    const int pages = int(dst->src[1]->ne[1]/page_rows);
    CUDA_CHECK(cudaMemsetAsync(r.device, 0, pages*sizeof(float), e.stream));
    if (!muse_observe::collect(ctx, dst, r.device, muse_kv_direct, handled, true)) return;
    CUDA_CHECK(cudaMemcpyAsync(r.incoming(), r.device, pages*sizeof(float), cudaMemcpyDeviceToHost, e.stream));
    r.trial = refresh_trial;
    r.pending_pages = pages;
    r.pending_frontier = refresh_frontier;
    ++refresh_stats.collected;
    check_refresh_parity(ctx, dst, r, pages);
}

static void finish_refresh() {
    const std::lock_guard<std::mutex> lock(state_mutex);
    const int device = ggml_cuda_get_device();
    std::vector<std::pair<int, cudaStream_t>> streams;
    int eligible = 0, complete = 0, similar = 0;
    for (const auto & entry : layers) {
        const auto & e = entry.second;
        if (e.request != current.request || e.pages <= 0) continue;
        ++eligible;
        if (e.refresh.trial != refresh_trial) continue;
        const auto stream = std::make_pair(e.device, e.stream);
        if (std::find(streams.begin(), streams.end(), stream) == streams.end()) streams.push_back(stream);
    }
    for (const auto & stream : streams) {
        ggml_cuda_set_device(stream.first);
        CUDA_CHECK(cudaStreamSynchronize(stream.second));
    }
    for (auto & entry : layers) {
        auto & e = entry.second;
        if (e.request != current.request || e.pages <= 0) continue;
        auto & r = e.refresh;
        if (r.trial != refresh_trial || !valid_refresh_mass(r.incoming(), r.pending_pages)) {
            r.pages = 0;
            continue;
        }
        const bool comparable = r.epoch == controller.evidence_epoch && r.pages > 0 && current.generated > r.generated;
        if (comparable && similar_refresh_mass(r.previous(), r.pages, r.incoming(), r.pending_pages) &&
                (!settings().cost_aware || stable_retrieval_pages(r.previous(), r.pages, r.incoming(), r.pending_pages))) {
            ++similar;
        }
        r.pages = r.pending_pages;
        r.frontier = r.pending_frontier;
        r.epoch = controller.evidence_epoch;
        r.generated = current.generated;
        r.latest = 1 - r.latest;
        r.trial = 0;
        ggml_cuda_set_device(e.device);
        blend_refresh<<<1, 256, 0, e.stream>>>(r.blended(), e.mass, e.pages, r.device, r.pages);
        CUDA_CHECK(cudaGetLastError());
        ++complete;
    }
    ggml_cuda_set_device(device);
    refresh_stats.published += complete;
    refresh_stats.fallback += eligible == 0 || complete != eligible;
    const bool covered = eligible > 0 && complete == eligible &&
            (!settings().cost_aware || refresh_work.long_ops == eligible);
    const bool stable = covered && stable_refresh_coverage(eligible, complete, similar);
    controller.accept_evidence(current.generated, stable, covered);
    if (settings().trace || validate_refresh()) {
        GGML_LOG_INFO("Muse 38j refresh request=%llu generated=%lld layers=%d observed=%d similar=%d stable=%d collected=%llu published=%llu reused=%llu fallback=%llu deferred=%llu forced=%llu\n",
                (unsigned long long)current.request, (long long)current.generated, eligible, complete, similar, int(stable),
                (unsigned long long)refresh_stats.collected, (unsigned long long)refresh_stats.published,
                (unsigned long long)refresh_stats.reused, (unsigned long long)refresh_stats.fallback,
                (unsigned long long)refresh_stats.deferred, (unsigned long long)refresh_stats.forced);
    }
}

static void abandon_refresh() {
    const std::lock_guard<std::mutex> lock(state_mutex);
    for (auto & entry : layers) {
        if (entry.second.refresh.trial == refresh_trial) entry.second.refresh.trial = 0;
    }
}

// Observe only prompt queries or the committed first row of a dense decode.
static evidence inspect(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool * handled = nullptr) {
    const auto * k = dst->src[1];
    if (!current.request || (!current.observe && !current.sparse() && !capture_refresh()) ||
            k->ne[1] <= settings().threshold || k->ne[1] > maximum_rows ||
            k->ne[1]%page_rows || dst->src[0]->ne[1] > (current.observe ? muse38kn::question::width() : capture_refresh() ? 64 : muse_prefill_limit()) ||
            !k->view_src || k->view_src->data != k->data) return {};
    const std::lock_guard<std::mutex> lock(state_mutex);
    if (current.observe) {
        layer & e = layers[k->data];
        if (!e.mass && e.device < 0) {
            e.device = ctx.device;
            if (cudaMalloc(&e.mass, maximum_pages*sizeof(float)) != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_WARN("Dense attention: using full history after evidence allocation failure\n");
                return {};
            }
        }
        if (!e.mass || e.device != ctx.device) return {};
        if (e.request != current.request) {
            e.request = current.request;
            e.pages = 0;
            e.logged = false;
            e.prioritized = false;
            e.values = settings().adaptive ? dst->src[2]->data : nullptr;
            e.refresh.pages = 0;
            e.refresh.trial = 0;
            e.stored.boundary = 0;
            e.stream = ctx.stream();
            CUDA_CHECK(cudaMemsetAsync(e.mass, 0, maximum_pages*sizeof(float), e.stream));
        }
        if (e.stream != ctx.stream()) return {};
        if (muse_observe::collect(ctx, dst, e.mass, muse_kv_direct, handled)) {
            e.pages = int(k->ne[1]/page_rows);
            if (settings().trace && current.remaining <= current.batch) {
                GGML_LOG_INFO("Dense attention observed request=%llu layer=%s width=%lld\n",
                        (unsigned long long)e.request, k->view_src->name, (long long)k->ne[1]);
            }
        }
        return {};
    }
    const auto it = layers.find(k->data);
    if (it == layers.end()) return {};
    auto & e = it->second;
    if (e.request != current.request || e.pages <= 0 || e.pages > k->ne[1]/page_rows ||
            e.device != ctx.device || e.stream != ctx.stream()) return {};
    if (capture_refresh()) {
        collect_refresh(ctx, dst, e, handled);
        return {};
    }
    const auto & r = e.refresh;
    const bool reuse = refresh_frontier >= r.frontier && r.pages > 0 && r.pages <= k->ne[1]/page_rows &&
            r.epoch == controller.evidence_epoch && e.values == dst->src[2]->data &&
            current.generated > r.generated && current.generated - r.generated <= int64_t(settings().interval)*2;
    if (current.focus.count && !e.prioritized) {
        prioritize<<<1, 32, 0, e.stream>>>(e.mass, e.pages, current.focus);
        if (reuse) prioritize<<<1, 32, 0, e.stream>>>(r.blended(), std::max(e.pages, r.pages), current.focus);
        CUDA_CHECK(cudaGetLastError());
        e.prioritized = true;
        if (settings().trace) {
            GGML_LOG_INFO("Dense anchored pages request=%llu layer=%s count=%d\n",
                    (unsigned long long)e.request, k->view_src->name, current.focus.count);
        }
    }
    if (settings().trace && !e.logged) {
        GGML_LOG_INFO("Dense attention reuse request=%llu layer=%s pages=%d rows=%d\n",
                (unsigned long long)e.request, k->view_src->name, e.pages, current.rows);
        e.logged = true;
    }
    const auto & b = e.stored;
    const bool valid = !muse_lc_reference && b.boundary && b.v == dst->src[2]->data && b.pitch == int(k->nb[1]);
    if (reuse) {
        ++refresh_stats.reused;
        return {r.blended(), std::max(e.pages, r.pages), valid ? b : bank{}};
    }
    return {e.mass, e.pages, valid ? b : bank{}};
}
} // namespace dense_attention
