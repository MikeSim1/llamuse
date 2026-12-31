#pragma once

#include "muse-38l-kv-policy.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace muse38l_kv {

static bool flag(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

static bool enabled() {
    static const bool enabled = flag("MUSE_38L") && flag("MUSE_38L_KV");
    return enabled;
}

static bool validate() {
    static const bool validate = flag("MUSE_38L_VALIDATE");
    return validate;
}

static size_t byte_budget() {
    static const size_t budget = [] {
        const char * env = std::getenv("MUSE_38L_KV_MIB");
        if (env) {
            char * end = nullptr;
            const long value = std::strtol(env, &end, 10);
            if (end != env && !*end && value >= 128 && value <= 4096) return size_t(value)*mib;
        }
        return (flag("MUSE_38L_VISION") ? 512 : 1024)*mib;
    }();
    return budget;
}

constexpr int secondary = 1;
constexpr size_t reserve = 640*mib;
constexpr size_t input_bytes = 512*1024;
constexpr int max_output_rows = 16*32;
constexpr size_t reduced_bytes = max_output_rows*state_width*sizeof(float);
constexpr size_t workspace_bytes = input_bytes + (remote_slots + 1)*reduced_bytes;

struct mirror {
    const void * values = nullptr;
    char * data = nullptr;
    coherence keys;
    coherence vals;
    size_t bytes = 0;
};

struct cache {
    std::mutex mutex;
    std::unordered_map<const void *, mirror> pages;
    size_t allocated = 0;
    char * workspace = nullptr;
    char * host = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t source_ready = nullptr;
    cudaEvent_t remote_ready = nullptr;
    cudaEvent_t complete = nullptr;
    bool in_use = false;
};

static cache & state() {
    static cache data;
    return data;
}

static bool supported(int primary) {
    const auto & info = ggml_cuda_info();
    return enabled() && primary == 0 && info.device_count > secondary &&
        info.devices[primary].cc == GGML_CUDA_CC_AMPERE_GA10X &&
        info.devices[secondary].cc == GGML_CUDA_CC_AMPERE_GA10X;
}

static void report_fallback(const char * reason) {
    static thread_local const char * reported = nullptr;
    if (reported != reason) GGML_LOG_INFO("Muse 38l secondary historical KV using primary path (%s)\n", reason);
    reported = reason;
}

static bool allocate(void ** dst, size_t bytes) {
    const auto error = cudaMalloc(dst, bytes);
    if (error == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        *dst = nullptr;
        return false;
    }
    CUDA_CHECK(error);
    return true;
}

// Frees only scratch and mirrors allocated by this component.
static void free_workspace(cache & c) {
    if (c.complete && c.in_use) CUDA_CHECK(cudaEventSynchronize(c.complete));
    if (c.stream) CUDA_CHECK(cudaStreamSynchronize(c.stream));
    const int previous = ggml_cuda_get_device();
    ggml_cuda_set_device(secondary);
    if (c.remote_ready) CUDA_CHECK(cudaEventDestroy(c.remote_ready));
    if (c.stream) CUDA_CHECK(cudaStreamDestroy(c.stream));
    if (c.workspace) CUDA_CHECK(cudaFree(c.workspace));
    if (c.host) CUDA_CHECK(cudaFreeHost(c.host));
    ggml_cuda_set_device(0);
    if (c.source_ready) CUDA_CHECK(cudaEventDestroy(c.source_ready));
    if (c.complete) CUDA_CHECK(cudaEventDestroy(c.complete));
    ggml_cuda_set_device(previous);
    c.remote_ready = c.source_ready = c.complete = nullptr;
    c.stream = nullptr;
    c.workspace = c.host = nullptr;
    c.in_use = false;
}

static bool prepare(cache & c) {
    if (c.workspace) return true;
    const int previous = ggml_cuda_get_device();
    ggml_cuda_set_device(secondary);
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto make = [&] {
        if (free_bytes <= reserve + workspace_bytes || byte_budget() <= workspace_bytes ||
                !allocate(reinterpret_cast<void **>(&c.workspace), workspace_bytes)) return false;
        auto create = [&](cudaError_t status) {
            if (status == cudaSuccess) return true;
            (void) cudaGetLastError();
            GGML_LOG_WARN("Muse 38l secondary KV initialization failed: %s\n", cudaGetErrorString(status));
            return false;
        };
        if (!create(cudaHostAlloc(reinterpret_cast<void **>(&c.host), input_bytes + reduced_bytes, cudaHostAllocPortable)) ||
            !create(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking)) ||
            !create(cudaEventCreateWithFlags(&c.remote_ready, cudaEventDisableTiming))) return false;
        ggml_cuda_set_device(0);
        return create(cudaEventCreateWithFlags(&c.source_ready, cudaEventDisableTiming)) &&
            create(cudaEventCreateWithFlags(&c.complete, cudaEventDisableTiming));
    };
    const bool ok = make();
    if (!ok) free_workspace(c);
    ggml_cuda_set_device(previous);
    return ok;
}

static mirror * get(cache & c, const ggml_tensor * k, const ggml_tensor * v, int first, int rows, int capacity, int pitch) {
    const auto old = c.pages.find(k->data);
    if (old != c.pages.end()) return old->second.values == v->data ? &old->second : nullptr;
    const size_t budget = byte_budget() - workspace_bytes;
    const int n = budget_rows(budget, 2*size_t(pitch), capacity-first);
    if (n < minimum_mirror_rows || rows-first < minimum_mirror_rows) return nullptr;
    size_t free_bytes = 0, total_bytes = 0;
    ggml_cuda_set_device(secondary);
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const size_t room = std::min(budget - c.allocated, free_bytes > reserve ? free_bytes-reserve : 0);
    const int fit = int(std::min(room/(2*size_t(pitch)*page_rows), size_t(n/page_rows)))*page_rows;
    const size_t bytes = 2*size_t(pitch)*fit;
    char * data = nullptr;
    const bool allocated = fit >= minimum_mirror_rows && allocate(reinterpret_cast<void **>(&data), bytes);
    ggml_cuda_set_device(0);
    if (!allocated) return nullptr;
    c.allocated += bytes;
    const coherence initial({first, first+fit});
    return &c.pages.emplace(k->data, mirror{v->data, data, initial, initial, bytes}).first->second;
}

static void refresh(const void * source, char * target, coherence & mirror, int rows, size_t pitch, cudaStream_t stream) {
    const auto write = [&](interval range) {
        if (range.empty()) return;
        CUDA_CHECK(cudaMemcpyAsync(target + size_t(range.begin-mirror.allocation.begin)*pitch,
            static_cast<const char *>(source) + size_t(range.begin)*pitch, size_t(range.end-range.begin)*pitch,
            cudaMemcpyDefault, stream));
    };
    write(mirror.changed(rows));
    write(mirror.growth(rows));
    mirror.commit(rows);
}

static void invalidate(const void * base, int first, int count) {
    if (!enabled() || !base || !count) return;
    auto & c = state();
    const std::lock_guard<std::mutex> lock(c.mutex);
    for (auto & [keys, entry] : c.pages) {
        if (base == keys) entry.keys.invalidate(first, count);
        if (base == entry.values) entry.vals.invalidate(first, count);
    }
}

static void release(const void * start, size_t size) {
    if (!enabled() || !start || !size) return;
    auto & c = state();
    const std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.workspace) return;
    const int previous = ggml_cuda_get_device();
    ggml_cuda_set_device(secondary);
    for (auto it = c.pages.begin(); it != c.pages.end();) {
        if (!inside(it->first, start, size) && !inside(it->second.values, start, size)) {
            ++it;
            continue;
        }
        CUDA_CHECK(cudaStreamSynchronize(c.stream));
        CUDA_CHECK(cudaFree(it->second.data));
        c.allocated -= it->second.bytes;
        it = c.pages.erase(it);
    }
    ggml_cuda_set_device(previous);
    if (c.pages.empty()) free_workspace(c);
}

} // namespace muse38l_kv

