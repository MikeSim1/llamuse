#pragma once

#include "muse-38g.h"
#include "muse-38g-page-policy.h"
#include "muse-38l-kv-cache.cuh"
#include "muse-38kn-prefetch.cuh"
#include "../muse-fastpp.h"
#include "../muse-38kn.h"

#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <array>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace muse_lc_pages {

struct bank_view {
    char * data = nullptr;
    int slots = 0;
};

struct bank {
    const void * values = nullptr;
    char * data = nullptr;
    int * tags = nullptr;
    int * hand = nullptr;
    int * previous = nullptr;
    int previous_count = 0;
    uint64_t request = 0;
    bool hit_verified = false;
    cudaEvent_t done = nullptr;
    int * older = nullptr;
    int older_count = 0;
    prefetch_move * prediction = nullptr;
    int next_set = 0;
    unsigned selection_round = 0;
    cudaStream_t worker = nullptr;
    cudaEvent_t planned = nullptr;
    cudaEvent_t prefetched = nullptr;
    bool verified_prefetch = false;
    dirty_range dirty;
    int slots = 0;
    int pitch = 0;
    int device = -1;
};

constexpr int evidence_max = 1152;
struct evidence_slot {
    int32_t * ids = nullptr;
    cudaEvent_t done = nullptr;
    uint64_t serial = 0;
    uint64_t epoch = 0;
    uint64_t request = 0;
    int count = 0;
    int first = 0;
    int end = 0;
    bool ranked = false;
};

struct evidence_ring {
    std::array<evidence_slot, 3> slots;
    int device = -1;
    bool attempted = false;
    uint64_t serial = 0;
    uint64_t epoch = 1;
};

static thread_local uint64_t expected_request = 0;
static std::mutex pages_mutex;
static std::unordered_map<const void *, bank> banks;
static std::unordered_map<const void *, evidence_ring> rings;

static bool option_38i(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

static bool transfer_38i() {
    static const bool enabled = muse_gsq_fastpp() && option_38i("MUSE_38I") &&
            option_38i("MUSE_38I_TRANSFER");
    return enabled;
}

static bool validate_transfer_38i() {
    static const bool validate = transfer_38i() && option_38i("MUSE_38I_VALIDATE");
    return validate;
}

static bool pages_enabled() {
    static const bool enabled = transfer_38i() || muse38g::enabled("MUSE_38G_PAGES");
    return enabled;
}

static bool evidence_enabled() {
    static const bool enabled = muse38g::enabled("MUSE_38G_HIDRAFT");
    return enabled;
}

static bool primary_layer(const void * base) {
    const std::lock_guard<std::mutex> lock(muse_select::mutex);
    const auto it = muse_select::writes.find(base);
    return it != muse_select::writes.end() && it->second.primary == base;
}

static bool try_alloc(void ** ptr, size_t size) {
    const cudaError_t result = cudaMalloc(ptr, size);
    if (result == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        *ptr = nullptr;
        return false;
    }
    CUDA_CHECK(result);
    return true;
}

static void create_bank(bank & b, int device, int slots, int pitch, cudaStream_t stream) {
    b.device = device;
    if (!slots) return;
    const size_t bytes = size_t(slots)*2*page_rows*pitch;
    void * data = nullptr;
    void * metadata = nullptr;
    if (!try_alloc(&data, bytes) ||
            !try_alloc(&metadata, sizeof(int)*(slots + slots/ways + (transfer_38i() ? max_pages : 0)))) {
        if (data) CUDA_CHECK(cudaFree(data));
        GGML_LOG_WARN("Muse %s historical page cache could not allocate %.2f MiB on CUDA%d. Using mapped KV.\n",
            transfer_38i() ? "38i" : "38g", bytes / 1048576.0, device);
        return;
    }

    b.data = static_cast<char *>(data);
    b.tags = static_cast<int *>(metadata);
    b.hand = b.tags + slots;
    if (transfer_38i()) b.previous = b.hand + slots/ways;
    b.slots = slots;
    b.pitch = pitch;
    CUDA_CHECK(cudaMemsetAsync(b.tags, -1, sizeof(int)*slots, stream));
    CUDA_CHECK(cudaMemsetAsync(b.hand, 0, sizeof(int)*(slots/ways), stream));
    CUDA_CHECK(cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(b.done, stream));
    static bool announced = false;
    if (!announced) {
        GGML_LOG_INFO("Muse %s historical GPU page cache active, %d rows per global layer\n",
                transfer_38i() ? "38i" : "38g", slots*page_rows);
        announced = true;
    }
}

static void init_prefetch(bank & b) {
    void * scratch = nullptr;
    if (!try_alloc(&scratch, sizeof(int) * max_pages + sizeof(prefetch_move) * prefetch_lanes)) return;
    cudaStream_t worker = nullptr;
    const auto status = cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking);
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        CUDA_CHECK(cudaFree(scratch));
        return;
    }
    CUDA_CHECK(status);
    b.worker = worker;
    b.older = static_cast<int *>(scratch);
    b.prediction = reinterpret_cast<prefetch_move *>(b.older + max_pages);
    CUDA_CHECK(cudaEventCreateWithFlags(&b.planned, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&b.prefetched, cudaEventDisableTiming));
}

static void validate_prefetch(bank & b, const ggml_tensor * k, const ggml_tensor * v,
        int candidates, cudaStream_t stream) {
    if (!muse38kn::validate() || b.verified_prefetch) return;

    std::array<prefetch_move, prefetch_lanes> moves{};
    CUDA_CHECK(cudaMemcpyAsync(moves.data(), b.prediction, candidates*sizeof(prefetch_move),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const size_t bytes = page_rows * b.pitch;
    for (int i = 0; i < candidates; ++i) {
        const auto & move = moves[i];
        if (move.slot < 0) continue;
        GGML_ASSERT(move.slot < b.slots && move.page >= 0 && move.page < int(k->ne[1]) / page_rows);
        std::vector<char> reference(bytes), fetched(bytes);
        for (int index = 0; index < 2; ++index) {
            const auto * base = static_cast<const char *>((index ? v : k)->data);
            CUDA_CHECK(cudaMemcpy(reference.data(), base + size_t(move.page)*bytes, bytes, cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(fetched.data(), b.data + (index*b.slots + move.slot)*bytes, bytes,
                cudaMemcpyDeviceToHost));
            GGML_ASSERT(reference == fetched);
        }
        GGML_LOG_INFO("Muse historical KV prefetch validated for page %d on CUDA%d\n", move.page, b.device);
        b.verified_prefetch = true;
        break;
    }
}

template<class Gather>
static bool with_bank(ggml_backend_cuda_context & ctx, const ggml_tensor * k, const ggml_tensor * v,
        muse_lc_recent_range hot_k, muse_lc_recent_range hot_v, const int * ids, int start, int stop,
        Gather && gather, bool * validate_hit = nullptr, bool question_evidence = false) {
    const bool transfer = transfer_38i();
    if (!pages_enabled() || muse_lc_reference || start >= stop || !k->view_src || !v->view_src ||
            k->view_src->data != k->data || v->view_src->data != v->data ||
            k->ne[1] <= 65536 || k->nb[1] != v->nb[1] ||
            (k->type != GGML_TYPE_Q4_0 && k->type != GGML_TYPE_Q8_0)) return false;
    if (transfer && (!question_evidence || !dense_attention::current.sparse() ||
            !muse_kv_is_mapped(k) || !muse_kv_is_mapped(v))) return false;

    const int prefix_end = std::min(hot_k.prefix_end, hot_v.prefix_end);
    const int recent_begin = std::max(hot_k.first, hot_v.first);
    const int recent_end = std::min(hot_k.end, hot_v.end);
    const int pitch = int(k->nb[1]);
    const auto stream = ctx.stream();
    const std::lock_guard<std::mutex> lock(pages_mutex);
    if (transfer) {
        // Do not allocate a bank during graph capture. The saved page IDs
        // have a different lifetime from graph-owned intermediate tensors.
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone || start < 0 || stop-start > max_pages) return false;
    }
    auto & b = banks[k->data];
    if (b.device < 0) {
        // Reserve fewer than the 64 pages used by the frozen 38f bank.
        static const int original_rows = dense_attention::parameter("MUSE_LC_38C_HOT", 0, 0, 65536, page_rows);
        static const int transfer_rows = muse38g::integer(
                "MUSE_38I_PAGE_ROWS", 60*page_rows, 0, 60*page_rows);
        const bool dynamic = transfer && k->buffer == v->buffer && muse_lc_resident::dynamic(k) &&
            muse_lc_resident::dynamic(v);
        const int budget = dynamic ? muse_lc_resident::budget(k).historical_slots : transfer
                ? std::max(0, std::min(original_rows/page_rows - 1, transfer_rows/page_rows))
                : muse38g::integer("MUSE_38G_PAGE_ROWS", 8192, 256, 65536)/page_rows;
        const int slots = budget/ways*ways;
        create_bank(b, ctx.device, slots, pitch, stream);
        b.values = v->data;
        if (b.data && transfer && muse38kn::enabled(22) && k->type == GGML_TYPE_Q4_0 &&
                v->type == GGML_TYPE_Q4_0 && pitch == 144 && k->ne[1] == v->ne[1] &&
                (uintptr_t(k->data) | uintptr_t(v->data)) % sizeof(uint4) == 0 &&
                ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
            init_prefetch(b);
        }
    }
    if (!b.data || b.device != ctx.device || b.values != v->data || b.pitch != pitch) return false;

    CUDA_CHECK(cudaStreamWaitEvent(stream, b.done, 0));
    ggml_cuda_pool_alloc<page_move> plan(ctx.pool(), stop);
    CUDA_CHECK(cudaMemsetAsync(plan.get()+start, -1, size_t(stop-start)*sizeof(page_move), stream));
    const int sets = b.slots/ways;
    int predicted = 0;
    if (transfer) {
        const auto request = dense_attention::current.request;
        if (request != b.request) {
            b.request = request;
            b.previous_count = b.older_count = 0;
            b.next_set = 0;
            b.selection_round = 0;
        }
        if (b.worker) {
            // Protect the mutable tail even when the recent resident ring is disabled.
            const int full_rows = int(k->ne[1]);
            // Limit optimistic reads on stable decode, where the demand
            // planner already hits most useful pages.
            const bool predict = b.selection_round++ % 4 == 2 && full_rows >= 262144;
            const int stop_page = predict ? (full_rows - 8192) / page_rows : 0;
            plan_prefetch<<<1, (sets+31)/32*32, 0, stream>>>(sets, ids, start, stop, prefix_end,
                recent_begin, recent_end, stop_page, b.dirty, b.tags, b.hand, b.previous, b.previous_count,
                b.older, b.older_count, plan.get(), b.prediction, b.next_set);
            if (b.older_count && stop_page) {
                predicted = std::min(sets, prefetch_lanes);
                b.next_set = (b.next_set + prefetch_lanes) % sets;
            }
            b.older_count = b.previous_count;
        } else {
            plan_repeated_pages<<<1, (sets+31)/32*32, 0, stream>>>(
                sets, ids, start, stop, prefix_end, recent_begin, recent_end, b.dirty, b.tags, b.hand,
                b.previous, b.previous_count, plan.get());
        }
        b.previous_count = stop-start;
    } else {
        plan_pages<<<1, (sets+31)/32*32, 0, stream>>>(
            sets, ids, start, stop, prefix_end, recent_begin, recent_end, b.dirty, b.tags, b.hand, plan.get());
    }
    CUDA_CHECK(cudaGetLastError());
    b.dirty = {};
    if (predicted) {
        CUDA_CHECK(cudaEventRecord(b.planned, stream));
        CUDA_CHECK(cudaStreamWaitEvent(b.worker, b.planned, 0));
        load_predicted_pages<<<dim3(predicted, 2), 128, 0, b.worker>>>(
            static_cast<const char *>(k->data), static_cast<const char *>(v->data), pitch, b.prediction,
            b.slots, b.data);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(b.prefetched, b.worker));
    }
    gather(plan.get(), bank_view{b.data, b.slots});
    if (predicted) {
        // Finish the copies before this layer publishes completion or a future
        // graph can rewrite its backing cache. Current consumers use disjoint slots.
        CUDA_CHECK(cudaStreamWaitEvent(stream, b.prefetched, 0));
        validate_prefetch(b, k, v, predicted, stream);
    }
    CUDA_CHECK(cudaEventRecord(b.done, stream));
    static const bool validate = muse38g::enabled("MUSE_38G_PAGE_VALIDATE");
    static bool hit_verified = false;
    static thread_local int validated_38i = 0;
    const bool check_38i = validate_transfer_38i() && validated_38i < 3 && !b.hit_verified;
    if ((validate && !hit_verified) || check_38i) {
        std::vector<page_move> selected(stop-start);
        CUDA_CHECK(cudaMemcpyAsync(selected.data(), plan.get()+start, selected.size()*sizeof(page_move),
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hits = std::count_if(selected.begin(), selected.end(), [](page_move move) { return move.hit >= 0; });
        if (hits) {
            GGML_LOG_INFO("Muse %s historical GPU page cache validation found %d hits in %d selected pages\n",
                    transfer ? "38i" : "38g", int(hits), stop-start);
            if (check_38i) {
                ++validated_38i;
                b.hit_verified = true;
                if (validate_hit) *validate_hit = true;
            } else {
                hit_verified = true;
            }
        }
    }
    return true;
}

static bool evidence_ready(const evidence_slot & slot) {
    if (!slot.serial) return true;
    const cudaError_t result = cudaEventQuery(slot.done);
    if (result == cudaErrorNotReady) return false;
    CUDA_CHECK(result);
    return true;
}

static void record_evidence(ggml_backend_cuda_context & ctx, const ggml_tensor * k, const int * selected,
        int first, int end, int row_first = 0, int row_end = max_pages*page_rows, bool ranked = false) {
    const uint64_t request = dense_attention::current.request;
    if (!evidence_enabled() || !request || muse_lc_reference || first < 0 || end <= first ||
            end-first > evidence_max || !k->view_src || !primary_layer(k->view_src->data)) return;

    const std::lock_guard<std::mutex> lock(pages_mutex);
    auto & ring = rings[k->view_src->data];
    if (!ring.attempted) {
        ring.device = ctx.device;
        ring.attempted = true;
        for (auto & slot : ring.slots) {
            void * host = nullptr;
            const cudaError_t rc = cudaMallocHost(&host, evidence_max*sizeof(int32_t));
            if (rc == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                break;
            }
            CUDA_CHECK(rc);
            slot.ids = static_cast<int32_t *>(host);
            CUDA_CHECK(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
        }
    }
    if (ring.device != ctx.device) return;

    evidence_slot * available = nullptr;
    for (auto & slot : ring.slots) {
        if (slot.ids && evidence_ready(slot) && (!available || slot.serial < available->serial)) available = &slot;
    }
    if (!available) return;

    available->serial = ++ring.serial;
    available->epoch = ring.epoch;
    available->request = request;
    available->count = end-first;
    available->first = row_first;
    available->end = std::min(row_end, int(k->ne[1]));
    available->ranked = ranked;
    CUDA_CHECK(cudaMemcpyAsync(available->ids, selected+first, size_t(end-first)*sizeof(int32_t),
        cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaEventRecord(available->done, ctx.stream()));
}

static void record_question(ggml_backend_cuda_context & ctx, const ggml_tensor * k) {
    const auto & phase = dense_attention::current;
    if (!evidence_enabled() || !phase.observe || phase.remaining > phase.batch ||
            muse_lc_reference || !primary_layer(k->data)) return;
    constexpr int keep = question_page_count, begin = 16, recent = 32;
    constexpr int threads = 256;
    ggml_cuda_pool_alloc<int> selected(ctx.pool(), keep);
    int end;
    {
        const std::lock_guard<std::mutex> lock(dense_attention::state_mutex);
        const auto it = dense_attention::layers.find(k->data);
        if (it == dense_attention::layers.end()) return;
        const auto & layer = it->second;
        if (!layer.mass || layer.request != phase.request || layer.device != ctx.device ||
                layer.stream != ctx.stream() || layer.pages <= begin+recent ||
                layer.pages != k->ne[1]/page_rows) return;
        end = layer.pages-recent;
        ranked_question_pages<<<1, threads, 0, ctx.stream()>>>(layer.mass, begin, end, selected.get());
        CUDA_CHECK(cudaGetLastError());
    }
    record_evidence(ctx, k, selected.get(), 0, keep, begin*page_rows, end*page_rows, true);
}

static int evidence(const void * base, int32_t * rows, int capacity) {
    const uint64_t active = dense_attention::current.request;
    const uint64_t request = active ? active : expected_request;
    if (!evidence_enabled() || !request || !base || !rows || capacity <= 0) return 0;
    const std::lock_guard<std::mutex> lock(pages_mutex);
    const auto it = rings.find(base);
    if (it == rings.end()) return 0;
    const auto & ring = it->second;
    const evidence_slot * latest = nullptr;
    for (const auto & slot : ring.slots) {
        if (slot.serial && slot.request == request && slot.epoch == ring.epoch && evidence_ready(slot) &&
                (!latest || slot.serial > latest->serial)) latest = &slot;
    }
    if (!latest) return 0;
    std::array<int, evidence_max> eligible_rows;
    int eligible_count = 0;
    for (int i = 0; i < latest->count; ++i) {
        const int key = latest->ids[i];
        if (key >= 0 && key < max_pages && key*page_rows >= latest->first &&
                (key+1)*page_rows <= latest->end) eligible_rows[eligible_count++] = key*page_rows;
    }
    // Cover the full selection when the draft only accepts a few candidates.
    if (latest->ranked) {
        const int n = std::min(capacity, eligible_count);
        std::copy_n(eligible_rows.begin(), n, rows);
        return n;
    }
    std::sort(eligible_rows.begin(), eligible_rows.begin()+eligible_count);
    eligible_count = int(std::unique(eligible_rows.begin(), eligible_rows.begin()+eligible_count)-eligible_rows.begin());
    const int count = std::min(capacity, eligible_count);
    for (int i = 0; i < count; ++i) rows[i] = eligible_rows[i*eligible_count/count];
    return count;
}

static void invalidate(const void * base, int first, int count) {
    muse38l_kv::invalidate(base, first, count);
    if (!base || !count || (!pages_enabled() && !evidence_enabled())) return;
    const std::lock_guard<std::mutex> lock(pages_mutex);
    const auto dirty_bank = [&](bank & b) {
        b.dirty.mark(first, count);
        if (count < 0) {
            b.previous_count = b.older_count = 0;
            b.next_set = 0;
            b.selection_round = 0;
        }
    };
    const auto it = banks.find(base);
    if (it != banks.end()) {
        dirty_bank(it->second);
    } else {
        for (auto & item : banks)
            if (item.second.values == base) dirty_bank(item.second);
    }
    if (count < 0) {
        const auto ring = rings.find(base);
        if (ring != rings.end()) ++ring->second.epoch;
    }
}

// Generic writes can update a restored or synthetic mapped tensor without
// passing through the llama KV row allocator. Key bounds follow byte writes;
// the per-batch physical write window remains the allocator's responsibility.
static void external_write(const ggml_tensor * tensor, size_t offset, size_t size) {
    if (!size || (!pages_enabled() && !evidence_enabled() && !muse_38g_mixed::enabled() &&
            !muse_select::reuse_enabled() && !dense_attention::adaptive_refresh_enabled())) return;
    const auto * base = tensor->view_src ? tensor->view_src : tensor;
    const auto address = reinterpret_cast<uintptr_t>(base->data);
    const auto view = reinterpret_cast<uintptr_t>(tensor->data);
    const size_t total = ggml_nbytes(base);
    if (!address || view < address || view-address >= total || offset >= total-(view-address) ||
            base->ne[0] != 256 || base->ne[1] > max_pages*page_rows || base->ne[2] != 1 || base->ne[3] != 1 ||
            !base->nb[1] || (base->type != GGML_TYPE_Q4_0 && base->type != GGML_TYPE_Q8_0)) return;

    const size_t lo = view-address+offset;
    const size_t hi = lo + std::min(size, total-lo);
    const int first = int(lo/base->nb[1]);
    const int end = int((hi + base->nb[1]-1)/base->nb[1]);
    invalidate(base->data, first, end-first);
    muse_lc_recent_dirty(base->data, first, end-first);
    muse_38g_mixed::dirty(base->data, first, end-first);
    {
        const std::lock_guard<std::mutex> lock(pages_mutex);
        const auto it = rings.find(base->data);
        if (it != rings.end()) ++it->second.epoch;
    }
    {
        const std::lock_guard<std::mutex> lock(muse_select::mutex);
        for (auto & e : muse_select::records) {
            if (e.base != base->data) continue;
            const int begin_page = std::min(int(e.valid.size()), first/e.page_rows);
            const int end_page = std::min(int(e.valid.size()), (end+e.page_rows-1)/e.page_rows);
            std::fill(e.valid.begin()+begin_page, e.valid.begin()+end_page, 0);
            e.shared_pages = 0;
            e.selection.dirty(first, end-first);
        }
    }
    dense_attention::invalidate_external(base->data, first, end-first);
}

static void release(const void * start, size_t size, bool bank_only = false) {
    if (!bank_only) muse38l_kv::release(start, size);
    if (!start || !size || (!pages_enabled() && !evidence_enabled())) return;
    const std::lock_guard<std::mutex> lock(pages_mutex);
    const auto inside = [&](const void * ptr) {
        const auto base = reinterpret_cast<uintptr_t>(start);
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        return addr >= base && addr-base < size;
    };
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    for (auto it = banks.begin(); it != banks.end();) {
        if (!inside(it->first) && !inside(it->second.values)) {
            ++it;
            continue;
        }
        const auto & b = it->second;
        if (b.done) {
            ggml_cuda_set_device(b.device);
            CUDA_CHECK(cudaEventSynchronize(b.done));
            CUDA_CHECK(cudaEventDestroy(b.done));
            if (b.worker) {
                CUDA_CHECK(cudaStreamDestroy(b.worker));
                CUDA_CHECK(cudaEventDestroy(b.planned));
                CUDA_CHECK(cudaEventDestroy(b.prefetched));
                CUDA_CHECK(cudaFree(b.older));
            }
            CUDA_CHECK(cudaFree(b.tags));
            CUDA_CHECK(cudaFree(b.data));
        }
        it = banks.erase(it);
    }
    if (!bank_only) {
        for (auto it = rings.begin(); it != rings.end();) {
            if (!inside(it->first)) {
                ++it;
                continue;
            }
            ggml_cuda_set_device(it->second.device);
            for (const auto & slot : it->second.slots) {
                if (!slot.done) continue;
                if (slot.serial) CUDA_CHECK(cudaEventSynchronize(slot.done));
                CUDA_CHECK(cudaEventDestroy(slot.done));
                CUDA_CHECK(cudaFreeHost(slot.ids));
            }
            it = rings.erase(it);
        }
    }
    if (device >= 0) ggml_cuda_set_device(device);
}

} // namespace muse_lc_pages
