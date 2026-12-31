#pragma once

#include "muse-38j-split-merge.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace muse38j_split {

static bool enabled() {
    static const bool on = [] {
        const char * main = std::getenv("MUSE_38J");
        const char * split = std::getenv("MUSE_38J_SPLIT");
        return main && std::strcmp(main, "1") == 0 && split && std::strcmp(split, "1") == 0;
    }();
    return on;
}

static bool validation() {
    static const bool on = [] {
        const char * value = std::getenv("MUSE_38J_VALIDATE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return on;
}

static bool output_supported(const ggml_tensor * dst) {
    return dst->type == GGML_TYPE_F32 && dst->ne[0] > 0 && dst->ne[0] <= 128 &&
        dst->ne[1] > 0 && dst->ne[1] <= 128 && (dst->ne[2] == 8 || dst->ne[2] == 16) &&
        dst->ne[3] == 1 && ggml_is_contiguous(dst);
}

static void launch_merge(ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        const float * states, int slots) {
    GGML_ASSERT(output_supported(dst) && slots > 0 && slots <= max_slots);
    merge<<<int(dst->ne[1]*dst->ne[2]), 128, 0, ctx.stream()>>>(
        states, static_cast<float *>(dst->data), int(dst->ne[0]), slots);
    CUDA_CHECK(cudaGetLastError());
}

template<class LaunchPartial>
static void validate_merge(ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        float * states, int slots, LaunchPartial & launch_partial) {
    struct checks {
        bool both = false;
        bool single = false;
    };
    static thread_local checks tested[2] = {};
    auto & check = tested[dst->ne[2] == 16];
    if (check.both) return;

    const auto stream = ctx.stream();
    const size_t state_width = size_t(dst->ne[0]) + 2;
    const size_t output_rows = size_t(dst->ne[1])*dst->ne[2];
    const size_t slot_rows = size_t(slots)*output_rows;
    std::vector<float> stats(2*slot_rows*2);
    CUDA_CHECK(cudaMemcpy2DAsync(stats.data(), 2*sizeof(float), states, state_width*sizeof(float),
        2*sizeof(float), 2*slot_rows, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    size_t useful_states[2] = {};
    std::vector<unsigned> placement(output_rows);
    for (size_t row = 0; row < 2*slot_rows; ++row) {
        const float maximum = stats[2*row];
        const float denominator = stats[2*row + 1];
        GGML_ASSERT(std::isfinite(denominator) && denominator >= 0.0f);
        if (denominator > 0.0f) {
            GGML_ASSERT(std::isfinite(maximum));
            const int side = row >= slot_rows;
            ++useful_states[side];
            placement[row % output_rows] |= 1u << side;
        }
    }
    const auto mixed_rows = std::count(placement.begin(), placement.end(), 3u);
    const bool mixed = mixed_rows > 0;
    if (!mixed && check.single) return;

    // The join is complete. Reuse one partition for reference states and the other for its output.
    auto reference = *dst;
    reference.data = states + slot_rows*state_width;
    launch_partial(stream, partition::all, states);
    launch_merge(ctx, &reference, states, slots);

    std::vector<float> actual(ggml_nelements(dst)), expected(actual.size());
    const size_t bytes = actual.size()*sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(actual.data(), dst->data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(expected.data(), reference.data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double max_error = 0.0, max_value = 0.0, squared_error = 0.0, squared_value = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        GGML_ASSERT(std::isfinite(actual[i]) && std::isfinite(expected[i]));
        const double value = expected[i];
        const double error = double(actual[i]) - value;
        max_error = std::max(max_error, std::fabs(error));
        max_value = std::max(max_value, std::fabs(value));
        squared_error += error*error;
        squared_value += value*value;
    }
    const double rms_error = std::sqrt(squared_error/actual.size());
    const double rms_value = std::sqrt(squared_value/actual.size());
    GGML_LOG_INFO("Muse 38j split KV validation width=%d resident_states=%zu mapped_states=%zu "
        "mixed_rows=%zu max_error=%.6g rms_error=%.6g\n", int(dst->ne[2]), useful_states[0], useful_states[1],
        size_t(mixed_rows), max_error, rms_error);
    // The tile kernel rounds P to FP16 before P*V. Independent partition maxima can shift that rounding.
    GGML_ASSERT(max_error <= 1e-4 + 1e-3*max_value && rms_error <= 1e-5 + 5e-4*rms_value);
    if (mixed) check.both = true;
    else check.single = true;
}

static bool concurrent_kernels(int device) {
    static thread_local int last_device = -1;
    static thread_local int supported = 0;
    if (last_device != device) {
        CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrConcurrentKernels, device));
        last_device = device;
    }
    return supported != 0;
}

static bool can_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int slots_per_partition) {
    if (!enabled() || !output_supported(dst) || slots_per_partition < 1 ||
            slots_per_partition > max_slots/2 || !concurrent_kernels(ctx.device)) return false;

    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    return capture == cudaStreamCaptureStatusNone;
}

// The side stream reads the mapped allocation directly. The original stream
// owns scratch, source readiness, the resident partials, and the final join.
template<class LaunchPartial>
static void launch(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int slots_per_partition,
        float * states, LaunchPartial && launch_partial) {
    const auto main = ctx.stream();
    const size_t words = size_t(slots_per_partition)*dst->ne[1]*dst->ne[2]*(dst->ne[0] + 2);
    const auto worker = ggml_fattn_kv_passes<muse_kv_block<16>>::pipeline(ctx);
    CUDA_CHECK(cudaEventRecord(worker.consumed, main));
    CUDA_CHECK(cudaStreamWaitEvent(worker.copy, worker.consumed, 0));
    launch_partial(worker.copy, partition::mapped, states + words);
    CUDA_CHECK(cudaEventRecord(worker.ready, worker.copy));
    launch_partial(main, partition::resident, states);
    CUDA_CHECK(cudaStreamWaitEvent(main, worker.ready, 0));
    launch_merge(ctx, dst, states, 2*slots_per_partition);
    static thread_local bool reported[2] = {};
    const int bucket = dst->ne[2] == 16;
    if (!reported[bucket]) {
        GGML_LOG_INFO("Muse 38j split KV width=%d slots_per_partition=%d\n", int(dst->ne[2]), slots_per_partition);
        reported[bucket] = true;
    }
    if (validation()) validate_merge(ctx, dst, states, slots_per_partition, launch_partial);
}

} // namespace muse38j_split
