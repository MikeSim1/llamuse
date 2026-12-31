#pragma once

// Linked correctness fixture. Deliberately uses the public ggml graph compute
// entry point, synthetic weights and a new backend. No model files or timings.
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"

namespace muse38l {
namespace {

struct check_context {
    ggml_context * host = ggml_init({1024 * 1024, nullptr, true});
    ggml_backend_buffer_t buf = nullptr;

    bool allocate(bool weights) {
        buf = ggml_backend_alloc_ctx_tensors_from_buft(host, ggml_backend_cuda_buffer_type(0));
        if (!buf) return false;
        if (weights) ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        return true;
    }
    ~check_context() {
        if (buf) ggml_backend_buffer_free(buf);
        if (host) ggml_free(host);
    }
};

struct check_route {
    ggml_backend_t backend;
    fixture route;

    explicit check_route(int peer)
        : backend(ggml_backend_cuda_init(0)),
          route{backend ? static_cast<ggml_backend_cuda_context *>(backend->context) : nullptr, {}} {
        route.opt.peer = peer;
        route.opt.ffn = true;
        route.opt.attn = true;
        route.opt.validate = true;
        route.opt.capacity = 256 * mib;
        testing = &route;
    }
    ~check_route() {
        testing = nullptr;
        if (backend) ggml_backend_free(backend);
    }
};

float generate(uint32_t & seed) {
    seed = seed * 1664525u + 1013904223u;
    return int((seed >> 16) & 65535u) / 32768.0f - 1.0f;
}

bool upload(ggml_tensor * w, uint32_t seed) {
    // Repeat a small set of generated rows to exercise the complete dimensions
    // without running a large CPU quantization job.
    const int k = int(w->ne[0]);
    const size_t stride = w->nb[1];
    std::vector<float> src(16 * k), imatrix(k, 1);
    std::vector<uint8_t> data(ggml_nbytes(w));
    for (auto & v : src) v = generate(seed) * (1.75f / std::sqrt(float(k)));
    if (ggml_quantize_chunk(w->type, src.data(), data.data(), 0, 16, k, imatrix.data()) != 16 * stride) {
        return false;
    }
    for (int row = 16; row < w->ne[1]; ++row) {
        std::memcpy(data.data() + row * stride, data.data() + (row % 16) * stride, stride);
    }
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
    return true;
}

// Submit distinct payloads to the same graph without the shadow branch's
// synchronizations. With two devices this also checks event/wire reuse.
bool check_queue(check_route & api, ggml_cgraph * graph, ggml_tensor * x, ggml_tensor * y,
        const std::vector<float> & inputs, const std::vector<float> & reference) {
    const size_t bytes = ggml_nbytes(x);
    if (inputs.size() != reference.size() || inputs.size() * sizeof(float) != 3 * bytes) return false;
    float * pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&pinned, 6 * bytes));
    std::memcpy(pinned, inputs.data(), 3 * bytes);
    float * actual = pinned + inputs.size();
    const auto owner = get_slot(*api.route.ctx);
    {
        std::lock_guard<std::mutex> guard(owner->lock);
        owner->runtime->opt.validate = false;
    }
    const uint64_t before = counter(ffn_nodes);
    bool ok = true;
    for (int p = 0; p < 3; ++p) {
        const size_t offset = p * (bytes / sizeof(float));
        ggml_backend_tensor_set_async(api.backend, x, pinned + offset, 0, bytes);
        if (ggml_backend_graph_compute_async(api.backend, graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ggml_backend_tensor_get_async(api.backend, y, actual + offset, 0, bytes);
    }
    ggml_backend_synchronize(api.backend);
    for (size_t i = 0; ok && i < reference.size(); ++i) {
        ok = std::isfinite(actual[i]) &&
            std::abs(actual[i] - reference[i]) <= 1.e-5f * (1.0f + std::abs(reference[i]));
    }
    CUDA_CHECK(cudaFreeHost(pinned));
    return ok && counter(ffn_nodes) == before + 3;
}

bool check_dispatch(int peer, bool quant) {
    check_context weights;
    check_route api(peer);
    if (!api.backend || !weights.host) return false;
    auto & opt = api.route.opt;
    opt.overlap = true;
    opt.adaptive = !quant;
    opt.graphs = true;
    opt.share = quant ? 32 : 38;
    opt.persist = quant;
    opt.quant = quant;
    auto make = [&](const char * name, int k, int m, ggml_type type) {
        auto * t = ggml_new_tensor_2d(weights.host, type, k, m);
        ggml_set_name(t, name);
        mark(t);
        return t;
    };
    auto * gate = make("blk.0.ffn_gate.weight", width, middle, GGML_TYPE_Q2_K);
    auto * up = make("blk.0.ffn_up.weight", width, middle, GGML_TYPE_IQ2_XS);
    auto * down = make("blk.0.ffn_down.weight", middle, width, GGML_TYPE_IQ3_XXS);
    auto * q = make("blk.0.attn_q.weight", width, 4096, GGML_TYPE_IQ3_XXS);
    auto * o = make("blk.0.attn_output.weight", 4096, width, GGML_TYPE_Q2_K);
    if (!weights.allocate(true)) return false;
    uint32_t seed = 1729;
    for (auto * t : {gate, up, down, q, o}) {
        if (!upload(t, ++seed)) return false;
    }
    const uint64_t old_epochs = counter(weight_epochs);
    const uint64_t old_samples = counter(observations);
    const uint64_t old_hits = counter(graph_hits);
    const uint64_t old_quant = counter(quant_tiles);
    const uint64_t old_validation = counter(validated_tiles);
    for (const int rows : {8, 65, 1}) {
        check_context work;
        if (!work.host) return false;
        auto * x = ggml_new_tensor_2d(work.host, GGML_TYPE_F32, width, rows);
        auto * query = ggml_mul_mat(work.host, q, x);
        auto * input = ggml_mul_mat(work.host, o, query);
        auto * a = ggml_mul_mat(work.host, gate, input);
        auto * b = ggml_mul_mat(work.host, up, input);
        auto * y = ggml_mul_mat(work.host, down, ggml_swiglu_split(work.host, a, b));
        auto * graph = ggml_new_graph_custom(work.host, 32, false);
        ggml_build_forward_expand(graph, y);
        // Use the graph allocator on verification rows to exercise the same
        // lifetime/alias decisions as the model scheduler. Other cases keep
        // distinct storage for all intermediates.
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
            rows == 8 ? ggml_gallocr_new(ggml_backend_cuda_buffer_type(0)) : nullptr, ggml_gallocr_free);
        if (graph->n_nodes != 6 || (rows == 8
            ? !alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph) : !work.allocate(false))) return false;
        std::vector<float> data(size_t(rows) * width), input_history, reference;
        for (int pass = 0; pass < (rows == 8 ? 3 : 1); ++pass) {
            const auto f = counter(ffn_nodes);
            const auto t = counter(attn_nodes);
            for (auto & v : data) v = generate(seed);
            if (rows == 8 || rows == 1) input_history.insert(input_history.end(), data.begin(), data.end());
            ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
            if (ggml_backend_graph_compute(api.backend, graph) != GGML_STATUS_SUCCESS ||
                counter(ffn_nodes) != f+1 || counter(attn_nodes) != t+2) {
                match split;
                const bool matched = find(graph, 2, true, true, split, true);
                GGML_LOG_ERROR("Muse 38l fixture missed live dispatch n=%d ffn=%llu attn=%llu "
                    "match=%d alias=%d/%d uses=%d extra=%d/%d/%d\n", rows,
                    static_cast<unsigned long long>(counter(ffn_nodes)-f),
                    static_cast<unsigned long long>(counter(attn_nodes)-t), int(matched),
                    int(input->data == y->data), int(match_detail::overlaps(input, y)),
                    ggml_node_get_use_count(graph, 1), int(gate->extra != nullptr),
                    int(up->extra != nullptr), int(down->extra != nullptr));
                return false;
            }
            ggml_backend_tensor_get(y, data.data(), 0, ggml_nbytes(y));
            if (!std::all_of(data.begin(), data.end(), [](float v) { return std::isfinite(v); }) ||
                !std::any_of(data.begin(), data.end(), [](float v) { return std::abs(v) > 1.e-6f; })) return false;
            if (rows == 8) reference.insert(reference.end(), data.begin(), data.end());
        }
        if (rows == 1 && !quant) {
            // Force a cold budget miss. Parent CUDA must still consume canonical
            // weights, without publishing stale results from the previous split.
            const uint64_t missed = counter(fallbacks);
            opt.capacity = 0;
            changed();
            ggml_backend_tensor_set(x, input_history.data(), 0, ggml_nbytes(x));
            if (ggml_backend_graph_compute(api.backend, graph) != GGML_STATUS_SUCCESS ||
                counter(fallbacks) <= missed) return false;
            std::vector<float> fallback(data.size());
            ggml_backend_tensor_get(y, fallback.data(), 0, ggml_nbytes(y));
            double delta = 0, scale = 0;
            for (size_t i = 0; i < data.size(); ++i) {
                if (!std::isfinite(fallback[i])) return false;
                const double d = double(fallback[i]) - data[i];
                delta += d * d;
                scale += double(data[i]) * data[i];
            }
            if (std::sqrt(delta / std::max(scale, 1.e-12)) > 0.035) return false;
        }
        if (rows == 8) {
            if (!check_queue(api, graph, x, y, input_history, reference)) return false;
            // Rebind identical tensor descriptors to new bytes. The previous
            // execution and both graph caches must be retired on next entry.
            if (!upload(down, 1367)) return false;
            opt.overlap = false;
            opt.graphs = false;
        }
    }
    const auto hits = counter(graph_hits) - old_hits;
    const bool vmm = ggml_cuda_info().devices[0].vmm && ggml_cuda_info().devices[peer].vmm;
    GGML_LOG_INFO("Muse 38l fixture peer=%d quant=%d graph_hits=%llu\n",
        peer, int(quant), static_cast<unsigned long long>(hits));
    return counter(weight_epochs) == old_epochs + (quant ? 2 : 3) && (!vmm || hits >= 24) &&
        (quant || counter(observations) > old_samples) &&
        counter(validated_tiles) == old_validation + 18 &&
        counter(quant_tiles) == old_quant + (quant ? 27 : 0);
}

} // namespace
} // namespace muse38l

extern "C" GGML_BACKEND_API int muse_38l_runtime_self_test_v1(int peer) {
    using namespace muse38l;
    if (testing || (peer != 0 && peer != 1) || ggml_backend_cuda_get_device_count() <= peer ||
        ggml_cuda_info().devices[0].cc != GGML_CUDA_CC_AMPERE_GA10X ||
        (peer == 1 && !supported_pair())) return 2;
    int previous = 0;
    CUDA_CHECK(cudaGetDevice(&previous));
    for (int device = peer; device >= 0; --device) {
        ggml_cuda_set_device(device);
        size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        if (free < 512 * mib) {
            CUDA_CHECK(cudaSetDevice(previous));
            return 3;
        }
    }
    const bool ok = check_dispatch(peer, false) && check_dispatch(peer, true);
    CUDA_CHECK(cudaSetDevice(previous));
    return ok ? 0 : 1;
}
