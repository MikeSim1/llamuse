#include "muse-38l-runtime.cuh"

#include "common-arch.cuh"
#include "common-context.cuh"
#include "ggml-cuda.h"
#include "internal-ops.cuh"
#include "muse-38g-graph-state.cuh"
#include "muse-38l-balance.h"
#include "muse-38l-graph.cuh"
#include "muse-38l-link.cuh"
#include "muse-38l-match.cuh"
#include "muse-38l-math.cuh"
#include "muse-38l-shards.cuh"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace muse38l {
namespace {

constexpr size_t mib = size_t(1) << 20;
constexpr int tile_rows = 64;
constexpr int width = match_detail::hidden;
constexpr int middle = match_detail::intermediate;
constexpr int slab = width * tile_rows;
constexpr int scratch_size = middle * tile_rows;

// These monotonic counters are exposed through the ggml backend registry so
// validation can tell a live split from the original one-device fallback.
enum metric : unsigned {
    ffn_nodes, attn_nodes, quant_tiles, persistent_tiles, parallel_tiles,
    graph_local, graph_peer, graph_hits, balanced_nodes, observations, changes,
    validated_tiles, fallbacks, weight_epochs, count_metrics
};
std::atomic<uint64_t> metrics[count_metrics]{};
std::atomic<uint64_t> epoch{1};

int integer(const char * name, int fallback, int lo, int hi) {
    const char * value = std::getenv(name);
    if (!value || !*value) return fallback;
    char * end = nullptr;
    const long n = std::strtol(value, &end, 10);
    return end && !*end && n >= lo && n <= hi ? int(n) : fallback;
}

struct options {
    int peer = 1;
    int share = 38;
    int ceiling = 50;
    size_t capacity = 4352 * mib;
    bool ffn = false;
    bool attn = false;
    bool quant = false;
    bool persist = false;
    bool overlap = false;
    bool graphs = false;
    bool adaptive = false;
    bool validate = false;
};

bool supported_pair() {
    const auto & info = ggml_cuda_info();
    if (info.device_count != 2 || info.physical_device_count != 2) return false;
    for (int device = 0; device < 2; ++device) {
        const auto & d = info.devices[device];
        if (d.cc != GGML_CUDA_CC_AMPERE_GA10X || d.physical_device != device ||
            d.physical_share_count != 1 || d.total_vram < (device ? 7680 : 11776) * mib) return false;
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        const char * wanted = device ? "NVIDIA GeForce RTX 3050" : "NVIDIA GeForce RTX 3060";
        if (!prop.canMapHostMemory || !prop.unifiedAddressing || std::strcmp(prop.name, wanted)) return false;
    }
    return true;
}

const options & config() {
    static const options runtime = [] {
        options opt;
        if (!requested("MUSE_38L") || (!requested("MUSE_38L_TP") && !requested("MUSE_38L_ATTN"))) return opt;
        if (!supported_pair()) {
            GGML_LOG_WARN("Muse 38l projections require a visible RTX 3060 and RTX 3050 in that order. Using the parent path.\n");
            return opt;
        }
        opt.ffn = requested("MUSE_38L_TP");
        opt.attn = requested("MUSE_38L_ATTN");
        opt.quant = requested("MUSE_38L_QUANT");
        opt.persist = requested("MUSE_38L_PERSIST");
        opt.overlap = requested("MUSE_38L_OVERLAP");
        opt.graphs = requested("MUSE_38L_GRAPHS");
        opt.adaptive = requested("MUSE_38L_BALANCE");
        opt.validate = requested("MUSE_38L_VALIDATE");
        opt.share = integer("MUSE_38L_SHARE", 38, 15, 50);
        opt.ceiling = integer("MUSE_38L_MIRROR_PCT", 50, 15, 50);
        opt.capacity = mib * integer("MUSE_38L_TP_MIB", requested("MUSE_38L_VISION") ? 3072 : 4352, 256, 6144);
        return opt;
    }();
    return runtime;
}

struct projections {
    ggml_tensor gate{}, up{}, down{};

    bool ffn() const { return gate.data != nullptr; }

    bool valid(int n) const {
        return math_compatible(down, n) && (!ffn() || (math_compatible(gate, n) && math_compatible(up, n)));
    }

    // Pointer, type, logical extent, physical row stride. The cache instance
    // owns all activation addresses and never changes them during its lifetime.
    graph_key key(int rows) const {
        graph_key k{};
        size_t p = 0;
        k.words[p++] = rows;
        for (const auto * t : {&gate, &up, &down}) {
            k.words[p++] = reinterpret_cast<uintptr_t>(t->data);
            k.words[p++] = uint64_t(t->type);
            k.words[p++] = t->ne[0];
            k.words[p++] = t->ne[1];
            k.words[p++] = t->nb[1];
        }
        return k;
    }
};

bool allocated(cudaError_t status) {
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
    }
    CUDA_CHECK(status);
    return true;
}

struct channel {
    void * host = nullptr;
    void * primary = nullptr;
    void * secondary = nullptr;
    bool init(int peer, bool quant) {
        ggml_cuda_set_device(0);
        if (!allocated(cudaHostAlloc(&host, wire_bytes(slab, quant), cudaHostAllocMapped | cudaHostAllocPortable))) {
            return false;
        }
        CUDA_CHECK(cudaHostGetDevicePointer(&primary, host, 0));
        ggml_cuda_set_device(peer);
        CUDA_CHECK(cudaHostGetDevicePointer(&secondary, host, 0));
        ggml_cuda_set_device(0);
        return true;
    }
    ~channel() {
        if (host) CUDA_CHECK(cudaFreeHost(host));
    }
};

struct branch {
    const int device;
    ggml_backend_cuda_context ctx;
    replay_cache graphs;
    cudaStream_t stream = nullptr;
    float * x = nullptr;
    float * y = nullptr;
    float * gate = nullptr;
    float * up = nullptr;
    float * other = nullptr;
    bool * guard = nullptr;

    explicit branch(int device_, bool enable_graphs)
        : device(device_), ctx(device_), graphs(device_, enable_graphs ? 256 : 0) {}

    bool init(bool capture) {
        ggml_cuda_set_device(device);
        stream = ctx.stream();
        const size_t bytes = (3 * slab + 2 * scratch_size) * sizeof(float);
        size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        if (free < bytes + 48 * mib || !allocated(cudaMalloc(&x, bytes))) return false;
        y = x + slab;
        gate = y + slab;
        up = gate + scratch_size;
        other = up + scratch_size;
        if (capture) guard = capture_guard(ctx);
        return true;
    }

    ~branch() {
        ggml_cuda_set_device(device);
        graphs.invalidate();
        if (x) CUDA_CHECK(cudaFree(x));
    }

    void compute(const projections & p, int n, float * dst) {
        if (p.ffn()) {
            matmul(ctx, p.gate, x, gate, n);
            matmul(ctx, p.up, x, up, n);
            swiglu(stream, gate, up, n * int(p.gate.ne[1]));
        }
        matmul(ctx, p.down, p.ffn() ? gate : x, dst, n);
    }

    void run(const projections & p, int n, metric which) {
        if (!guard) {
            compute(p, n, y);
            return;
        }
        auto submit = [&] {
            cudaStreamCaptureStatus capturing{};
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capturing));
            struct reset {
                bool & flag;
                ~reset() { flag = false; }
            } restore{*guard};
            *guard = capturing != cudaStreamCaptureStatusNone;
            compute(p, n, y);
        };
        const auto old_hits = graphs.statistics().hits;
#ifdef MUSE_38G_VMM_CAPTURE
        try {
#endif
            if (graphs.run(stream, p.key(n), submit)) {
                ++metrics[which];
                if (graphs.statistics().hits != old_hits) ++metrics[graph_hits];
            }
#ifdef MUSE_38G_VMM_CAPTURE
        } catch (const muse_38g_capture_growth &) {
            // replay_cache ended the failed capture. No work from it executed.
            compute(p, n, y);
        }
#endif
    }
};

struct sample {
    cudaEvent_t start = nullptr;
    cudaEvent_t left_start = nullptr;
    cudaEvent_t left = nullptr;
    cudaEvent_t right = nullptr;
    int total = 0, rows = 0, share = 0;
    bool pending = false;

    void init() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&left_start));
        CUDA_CHECK(cudaEventCreate(&left));
        CUDA_CHECK(cudaEventCreate(&right));
    }

    ~sample() {
        if (start) CUDA_CHECK(cudaEventDestroy(start));
        if (left_start) CUDA_CHECK(cudaEventDestroy(left_start));
        if (left) CUDA_CHECK(cudaEventDestroy(left));
        if (right) CUDA_CHECK(cudaEventDestroy(right));
    }

    void collect(balance & policy) {
        if (!pending) return;
        for (auto event : {left, right}) {
            const auto status = cudaEventQuery(event);
            if (status == cudaErrorNotReady) return;
            CUDA_CHECK(status);
        }
        float local_ms = 0, peer_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&local_ms, left_start, left));
        CUDA_CHECK(cudaEventElapsedTime(&peer_ms, start, right));
        policy.observe(total, rows, share, local_ms, peer_ms);
        ++metrics[observations];
        pending = false;
    }
};

struct state {
    options opt;
    uint64_t generation;
    shard_cache shards;
    branch local, remote;
    channel forward, backward;
    balance policy;
    std::array<sample, 8> samples{};
    cudaStream_t transport = nullptr;
    cudaEvent_t ready = nullptr, sent = nullptr, done = nullptr, returned = nullptr;
    cudaEvent_t consumed = nullptr;
    bool in_flight = false;
    bool available = false;
    size_t next_sample = 0;
    std::unordered_map<const ggml_tensor *, int> ceilings;

    explicit state(const options & settings)
        : opt(settings), generation(epoch.load()), shards(settings.peer, settings.capacity),
          local(0, settings.graphs), remote(settings.peer, settings.graphs) {
        available = init();
        ggml_cuda_set_device(0);
    }

    bool init() {
        if (!local.init(opt.graphs) || !remote.init(opt.graphs) ||
            !forward.init(opt.peer, opt.quant) || !backward.init(opt.peer, opt.quant)) return false;
        ggml_cuda_set_device(0);
        CUDA_CHECK(cudaStreamCreateWithFlags(&transport, cudaStreamNonBlocking));
        for (auto * e : {&ready, &sent, &done, &consumed}) {
            CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        }
        if (opt.adaptive) {
            for (auto & slot : samples) slot.init();
        }
        ggml_cuda_set_device(opt.peer);
        CUDA_CHECK(cudaEventCreateWithFlags(&returned, cudaEventDisableTiming));
        ggml_cuda_set_device(0);
        return true;
    }

    ~state() {
        // consumed also covers the final reduction that can still be reading
        // these buffers on the caller's stream after both branch kernels finish.
        ggml_cuda_set_device(0);
        if (in_flight) CUDA_CHECK(cudaEventSynchronize(consumed));
        if (transport) CUDA_CHECK(cudaStreamSynchronize(transport));
        if (local.stream) CUDA_CHECK(cudaStreamSynchronize(local.stream));
        ggml_cuda_set_device(opt.peer);
        if (remote.stream) CUDA_CHECK(cudaStreamSynchronize(remote.stream));
        if (returned) CUDA_CHECK(cudaEventDestroy(returned));
        ggml_cuda_set_device(0);
        if (transport) CUDA_CHECK(cudaStreamDestroy(transport));
        for (auto e : {ready, sent, done, consumed}) {
            if (e) CUDA_CHECK(cudaEventDestroy(e));
        }
    }

    int mirror(const match & m, int total, cudaStream_t main) {
        const auto found = ceilings.find(m.down);
        if (found != ceilings.end()) return found->second;
        const bool ffn = m.gate != nullptr;
        const int upper = std::min(opt.ceiling, opt.adaptive ? opt.share + 6 : opt.share);
        int max = ((total * upper + 12800) / 25600) * 256;
        // Fit the complete block before allocating any member. Allow the last
        // eligible layer to take a smaller, still useful share of the budget.
        const size_t remaining = opt.capacity - shards.used_bytes();
        const int minimum = std::max(256, ((total * std::max(15, opt.share - 6) + 12800) / 25600) * 256);
        for (; max >= minimum; max -= 256) {
            const size_t bytes = ffn ? size_t(max) * (m.gate->nb[1] + m.up->nb[1]) +
                size_t(m.down->ne[1]) * ggml_row_size(m.down->type, max) : size_t(max) * m.down->nb[1];
            if (bytes <= remaining) break;
        }
        if (max < minimum || (ffn && (!shards.ensure(*m.gate, false, max, main) ||
                !shards.ensure(*m.up, false, max, main))) || !shards.ensure(*m.down, ffn, max, main)) {
            // Do not retry a cold, unavailable shard at each generated token.
            max = 0;
        }
        ceilings.emplace(m.down, max);
        return max;
    }

    bool split(const match & m, int n, int share, projections & a, projections & b) const {
        if (m.gate && (!shards.split(*m.gate, false, share, a.gate, b.gate) ||
                       !shards.split(*m.up, false, share, a.up, b.up))) return false;
        return shards.split(*m.down, m.gate != nullptr, share, a.down, b.down) &&
            a.valid(n) && b.valid(n);
    }

    sample * take_sample(int total, int rows, int share) {
        if (!opt.adaptive) return nullptr;
        auto & slot = samples[next_sample++ % samples.size()];
        if (slot.pending) return nullptr;
        slot.total = total;
        slot.rows = rows;
        slot.share = share;
        return &slot;
    }

    // The reference always uses full canonical weights on CUDA0 and the
    // original input. This path is explicitly diagnostic and synchronizes.
    bool verify(const match & m, const float * output, int n, cudaStream_t main) {
        projections full{};
        if (m.gate) {
            full.gate = *m.gate;
            full.up = *m.up;
        }
        full.down = *m.down;
        CUDA_CHECK(cudaStreamSynchronize(main));
        local.compute(full, n, local.other);
        const size_t count = size_t(m.down->ne[1]) * n;
        std::vector<float> expected(count), actual(count);
        CUDA_CHECK(cudaMemcpyAsync(expected.data(), local.other, count * sizeof(float),
            cudaMemcpyDeviceToHost, local.stream));
        CUDA_CHECK(cudaMemcpyAsync(actual.data(), output, count * sizeof(float),
            cudaMemcpyDeviceToHost, local.stream));
        CUDA_CHECK(cudaStreamSynchronize(local.stream));
        double diff = 0, norm = 0;
        float maximum = 0, error = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(expected[i]) || !std::isfinite(actual[i])) return false;
            maximum = std::max(maximum, std::abs(expected[i]));
            error = std::max(error, std::abs(expected[i] - actual[i]));
            const double d = double(expected[i]) - actual[i];
            norm += double(expected[i]) * expected[i];
            diff += d * d;
        }
        const double relative = std::sqrt(diff / std::max(norm, double(count) * 1e-12));
        // Different quantized matmul reduction trees can perturb the next
        // activation quantizer. Q8 transport introduces a second rounding step.
        const double limit = opt.quant ? 0.06 : 0.015;
        const bool ok = (relative <= limit || error <= 1e-5f) &&
            error <= (opt.quant ? 0.15f : 0.06f) * maximum + 1e-5f;
        if (!ok || metrics[validated_tiles].load() == 0) {
            GGML_LOG_INFO("Muse 38l validation %s n=%d relative_RMS=%.6g max=%.6g quant=%d %s\n",
                m.down->name, n, relative, double(error), int(opt.quant), ok ? "passed" : "FAILED");
        }
        if (ok) ++metrics[validated_tiles];
        return ok;
    }

    void enqueue(const match & m, const projections & a, const projections & b, int n,
            const float * src, float * dst, cudaStream_t main, sample * times) {
        const int inputs = n * int(m.input->ne[0]);
        const int right = n * int(b.down.ne[1]);
        const int outputs = n * int(m.down->ne[1]);
        if (times) CUDA_CHECK(cudaEventRecord(times->start, main));
        CUDA_CHECK(cudaEventRecord(ready, main));
        CUDA_CHECK(cudaStreamWaitEvent(transport, ready, 0));
        CUDA_CHECK(send(transport, src, forward.primary, inputs, opt.quant, opt.persist));
        CUDA_CHECK(cudaEventRecord(sent, transport));

        // No P2P or spin waits. A cross-device wait snapshots the producer's
        // latest event. The next tile is ordered by the consumer on main.
        ggml_cuda_set_device(opt.peer);
        CUDA_CHECK(cudaStreamWaitEvent(remote.stream, sent, 0));
        CUDA_CHECK(receive(remote.stream, forward.secondary, remote.x, inputs, opt.quant, opt.persist, false));
        remote.run(b, n, graph_peer);
        CUDA_CHECK(send(remote.stream, remote.y, backward.secondary, right, opt.quant, opt.persist));
        CUDA_CHECK(cudaEventRecord(returned, remote.stream));

        ggml_cuda_set_device(0);
        if (times) {
            // All timing events live on CUDA0. The right measurement
            // includes both PCIe transfers and the wait for the peer's result.
            CUDA_CHECK(cudaStreamWaitEvent(transport, returned, 0));
            CUDA_CHECK(cudaEventRecord(times->right, transport));
            times->pending = true;
        }
        CUDA_CHECK(cudaStreamWaitEvent(local.stream, opt.overlap ? ready : returned, 0));
        if (times) CUDA_CHECK(cudaEventRecord(times->left_start, local.stream));
        CUDA_CHECK(cudaMemcpyAsync(local.x, src, inputs * sizeof(float), cudaMemcpyDeviceToDevice, local.stream));
        local.run(a, n, graph_local);
        if (times) CUDA_CHECK(cudaEventRecord(times->left, local.stream));
        CUDA_CHECK(cudaEventRecord(done, local.stream));

        CUDA_CHECK(cudaStreamWaitEvent(main, done, 0));
        CUDA_CHECK(cudaStreamWaitEvent(main, returned, 0));
        if (m.gate) {
            CUDA_CHECK(receive(main, backward.primary, local.y, outputs, opt.quant, opt.persist, true));
            CUDA_CHECK(cudaMemcpyAsync(dst, local.y, outputs * sizeof(float), cudaMemcpyDeviceToDevice, main));
        } else {
            CUDA_CHECK(receive(main, backward.primary, local.other, right, opt.quant, opt.persist, false));
            const size_t left_bytes = size_t(a.down.ne[1]) * sizeof(float);
            const size_t right_bytes = size_t(b.down.ne[1]) * sizeof(float);
            const size_t pitch = left_bytes + right_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(dst, pitch, local.y, left_bytes, left_bytes, n, cudaMemcpyDeviceToDevice, main));
            CUDA_CHECK(cudaMemcpy2DAsync(dst + a.down.ne[1], pitch, local.other, right_bytes, right_bytes, n,
                cudaMemcpyDeviceToDevice, main));
        }
        CUDA_CHECK(cudaEventRecord(consumed, main));
        in_flight = true;
        if (opt.quant) ++metrics[quant_tiles];
        if (opt.persist) ++metrics[persistent_tiles];
        if (opt.overlap) ++metrics[parallel_tiles];
        if (opt.validate && !verify(m, dst, n, main)) {
            GGML_ABORT("Muse 38l diverged from the canonical validation branch for %s", m.down->name);
        }
    }

    bool run(const match & m, cudaStream_t main) {
        if (!available) return false;
        const int rows = int(m.input->ne[1]);
        const int total = int(m.gate ? m.gate->ne[1] : m.down->ne[1]);
        const int ceiling = mirror(m, total, main);
        if (!ceiling) return false;
        for (auto & slot : samples) slot.collect(policy);
        const int share = policy.choose(total, rows, opt.share, ceiling);
        projections a, b;
        if (!share || !split(m, rows, share, a, b)) return false;
        if (opt.adaptive) {
            ++metrics[balanced_nodes];
            if (share != std::min(ceiling, ((total * opt.share + 12800) / 25600) * 256)) ++metrics[changes];
        }
        const auto * x = static_cast<const float *>(m.input->data);
        auto * y = static_cast<float *>(m.out->data);
        for (int first = 0; first < rows; first += tile_rows) {
            const int n = std::min(tile_rows, rows - first);
            enqueue(m, a, b, n, x + first * m.input->ne[0], y + first * m.out->ne[0],
                main, first == 0 ? take_sample(total, rows, share) : nullptr);
        }
        if (++metrics[m.gate ? ffn_nodes : attn_nodes] == 1) {
            GGML_LOG_INFO("Muse 38l split %s primary=%d peer=%d CUDA%d rows=%d link=%s overlap=%d graphs=%d\n",
                m.down->name, total-share, share, opt.peer, rows, opt.quant ? "q8" : "f32",
                int(opt.overlap), int(local.guard && remote.guard));
        }
        return true;
    }
};

struct slot {
    std::mutex lock;
    std::unique_ptr<state> runtime;
};

std::mutex registry_lock;
std::unordered_map<const ggml_backend_cuda_context *, std::shared_ptr<slot>> registry;

std::shared_ptr<slot> get_slot(const ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> guard(registry_lock);
    auto & item = registry[&ctx];
    if (!item) item = std::make_shared<slot>();
    return item;
}

bool owned(const ggml_tensor * t) {
    return t && t->buffer && ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cuda_buffer_type(0);
}

bool eligible(const ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i, const options & opt, match & m) {
    if (ctx.device != 0 || ctx.curr_stream_no != 0 || !graph || i < 0 || i >= graph->n_nodes ||
        !find(graph, i, opt.ffn, opt.attn, m, true)) return false;
    if (!owned(m.input) || !owned(m.out) || (reinterpret_cast<uintptr_t>(m.input->data) & 15U)) return false;
    for (const auto * w : {m.gate, m.up, m.down}) {
        if (w && (!tagged(w) || !owned(w) || !math_compatible(*w, int(m.input->ne[1])))) return false;
    }
    for (int j = i + 1; j <= i + m.skip; ++j) {
        if (ggml_cuda_internal_async_reads(ctx, graph->nodes[j])) return false;
    }
    return true;
}

// A private synthetic fixture can exercise the live backend with two lanes on
// one SM86. It never changes device mapping for an existing inference context.
struct fixture {
    const ggml_backend_cuda_context * ctx;
    options opt;
};
thread_local const fixture * testing = nullptr;
const options & active(const ggml_backend_cuda_context & ctx) {
    return testing && testing->ctx == &ctx ? testing->opt : config();
}
} // namespace

uint64_t counter(unsigned index) {
    return index < count_metrics ? metrics[index].load() : 0;
}

bool canonical(const ggml_tensor * t, int device) {
    if (device != 0 || !tagged(t)) return false;
    const auto & opt = testing ? testing->opt : config();
    return (opt.ffn && ffn_weight(t, true)) || (opt.attn && attn_weight(t, true));
}

bool graph_active(const ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    if (ctx.device != 0 || !graph) return false;
    const auto & opt = active(ctx);
    if (!opt.ffn && !opt.attn) return false;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (node && node->op == GGML_OP_MUL_MAT && tagged(node->src[0]) &&
            node->type == GGML_TYPE_F32 && node->ne[1] >= 1 && node->ne[1] <= 512 &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->src[1] && node->src[1]->type == GGML_TYPE_F32) {
            return true;
        }
    }
    return false;
}

void changed() {
    epoch.fetch_add(1, std::memory_order_release);
}

void release(ggml_backend_cuda_context & ctx) {
    std::shared_ptr<slot> retired;
    {
        std::lock_guard<std::mutex> guard(registry_lock);
        auto it = registry.find(&ctx);
        if (it == registry.end()) return;
        retired = std::move(it->second);
        registry.erase(it);
    }
    std::lock_guard<std::mutex> guard(retired->lock);
    retired->runtime.reset();
}

int dispatch(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    const auto & opt = active(ctx);
    match m;
    if (!eligible(ctx, graph, i, opt, m)) return -1;
    auto main = ctx.stream();
    cudaStreamCaptureStatus capture{};
    CUDA_CHECK(cudaStreamIsCapturing(main, &capture));
    if (capture != cudaStreamCaptureStatusNone) return -1;
    const auto owner = get_slot(ctx);
    std::lock_guard<std::mutex> guard(owner->lock);
    auto & runtime = owner->runtime;
    if (!runtime || runtime->generation != epoch.load(std::memory_order_acquire)) {
        runtime.reset();
        runtime = std::make_unique<state>(opt);
        ++metrics[weight_epochs];
    }
    const bool completed = runtime->run(m, main);
    ggml_cuda_set_device(0);
    if (!completed) {
        if (++metrics[fallbacks] == 1) {
            GGML_LOG_WARN("Muse 38l shard unavailable for %s (%zu MiB mirrored), retaining the canonical CUDA0 projection.\n",
                m.down->name, runtime->shards.used_bytes() / mib);
        }
        return -1;
    }
    return m.skip;
}

} // namespace muse38l

#include "muse-38l-runtime-test.cuh"
