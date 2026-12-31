#pragma once

#include "muse-38l-kv-cache.cuh"
#include "muse-38l-kv-collapse.cuh"
#include "muse-38j-paged-kernel.cuh"
#include "muse-38j-split.cuh"

namespace muse38l_kv {

using muse38j_paged::attention;
using muse38j_paged::input;
using muse38j_paged::source;

static void validate_output(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, source src, input in,
        int pages, int slots, interval active, float * states) {
    if (!validate()) return;
    static thread_local bool checked[2] = {};
    const int bucket = in.queries == 16;
    if (checked[bucket]) return;
    const size_t count = ggml_nelements(dst);
    std::vector<float> actual(count), expected(count);
    const auto stream = ctx.stream();
    std::vector<int> selected(pages);
    CUDA_CHECK(cudaMemcpyAsync(selected.data(), src.ids, size_t(pages)*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto on_secondary = std::count_if(selected.begin(), selected.end(), [&](int id) {
        return id*page_rows >= active.begin && id*page_rows < active.end;
    });
    if (on_secondary <= 0) return;
    CUDA_CHECK(cudaMemcpyAsync(actual.data(), dst->data, count*sizeof(float), cudaMemcpyDeviceToHost, stream));
    attention<false,8,false,true><<<dim3(slots, in.queries/8, 2), dim3(32,8), 0, stream>>>(
        src, in, pages, muse38j_split::partition::all, states);
    CUDA_CHECK(cudaGetLastError());
    auto reference = *dst;
    reference.data = states + size_t(slots)*in.queries*32*state_width;
    muse38j_split::launch_merge(ctx, &reference, states, slots);
    CUDA_CHECK(cudaMemcpyAsync(expected.data(), reference.data, count*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double max_error = 0.0, max_value = 0.0, squared_error = 0.0, squared_value = 0.0;
    for (size_t i = 0; i < count; ++i) {
        GGML_ASSERT(std::isfinite(actual[i]) && std::isfinite(expected[i]));
        const double error = double(actual[i])-expected[i];
        const double value = expected[i];
        max_error = std::max(max_error, std::fabs(error));
        max_value = std::max(max_value, std::fabs(value));
        squared_error += error*error;
        squared_value += value*value;
    }
    const double rms = std::sqrt(squared_error/count);
    GGML_ASSERT(max_error <= 1e-4 + 1e-3*max_value && rms <= 1e-5 + 5e-4*std::sqrt(squared_value/count));
    GGML_LOG_INFO("Muse 38l secondary historical KV validated width=%d CUDA1_pages=%zu max_error=%.6g rms=%.6g\n",
        in.queries, size_t(on_secondary), max_error, rms);
    // The test temporarily reused the output tail for reference values.
    CUDA_CHECK(cudaMemcpyAsync(dst->data, actual.data(), count*sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    checked[bucket] = true;
}

static bool run(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, source src, input in,
        int pages, int primary_slots, float * states, size_t scratch_bytes) {
    if (!enabled()) return false;
    if (!supported(ctx.device)) {
        report_fallback("secondary SM86 GPU unavailable");
        return false;
    }
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * q = dst->src[0];
    if (!in.tree_mask || in.dense_mask || !src.ids || !k->view_src || !v->view_src ||
            !muse_kv_is_mapped(k) || !muse_kv_is_mapped(v) || primary_slots <= 0 ||
            (in.queries != 8 && in.queries != 16) || pages <= 0 || pages > 4096 ||
            k->view_src->data != k->data || v->view_src->data != v->data) return false;
    // Loop guard limits the copy to the extent of the strided query view.
    const size_t query_bytes = ggml_nbytes(q);
    const size_t descriptor_bytes = muse38j::tree_mask_words(in.queries)*sizeof(int32_t);
    const size_t descriptor_offset = (query_bytes + 15) & ~size_t(15);
    const size_t ids_offset = (descriptor_offset + descriptor_bytes + 15) & ~size_t(15);
    const size_t ids_bytes = size_t(pages)*sizeof(int);
    const size_t copy_bytes = ids_offset + ids_bytes;
    const int output_rows = in.queries*32;
    const size_t words = size_t(output_rows)*state_width;
    if (copy_bytes > input_bytes || scratch_bytes < 2*words*sizeof(float)) return false;
    const int slots = std::min(primary_slots, int(scratch_bytes/(words*sizeof(float)))-1);
    const int secondary_slots = std::min(remote_slots, slots);
    if (slots < 1 || slots >= muse38j_split::max_slots) return false;
    const int rows = int(k->ne[1]);
    const int capacity = int(std::min(k->view_src->ne[1], v->view_src->ne[1]));
    const int first = std::max({src.hot_k.prefix_end, src.hot_v.prefix_end, muse_lc_resident::prefix_rows()});
    const int begin = ((first + page_rows - 1)/page_rows)*page_rows;
    if (rows < begin + minimum_mirror_rows || capacity < rows || capacity > 1048576) return false;
    const auto main = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(main, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;

    auto & c = state();
    const std::lock_guard<std::mutex> lock(c.mutex);
    if (!prepare(c)) {
        report_fallback("workspace or free-memory reserve");
        return false;
    }
    auto * mirror = get(c, k, v, begin, rows, capacity, muse38j_paged::pitch);
    if (!mirror) {
        report_fallback("page allocation budget");
        return false;
    }
    const auto active = intersect(mirror->keys.allocation, {begin, rows/page_rows*page_rows});
    if (active.end-active.begin < minimum_mirror_rows) return false;
    const size_t pitch = muse38j_paged::pitch;
    const size_t local_state_bytes = words*sizeof(float);
    if (c.in_use) CUDA_CHECK(cudaStreamWaitEvent(main, c.complete, 0));
    CUDA_CHECK(cudaMemcpyAsync(c.host, in.q, query_bytes, cudaMemcpyDeviceToHost, main));
    CUDA_CHECK(cudaMemcpyAsync(c.host+descriptor_offset, in.tree_mask, descriptor_bytes, cudaMemcpyDeviceToHost, main));
    CUDA_CHECK(cudaMemcpyAsync(c.host+ids_offset, src.ids, ids_bytes, cudaMemcpyDeviceToHost, main));
    CUDA_CHECK(cudaEventRecord(c.source_ready, main));

    auto local = src;
    local.peer_begin = active.begin;
    local.peer_end = active.end;
    local.peer_only = false;
    attention<false,8,false,true,true><<<dim3(slots, in.queries/8, 2), dim3(32,8), 0, main>>>(
        local, in, pages, muse38j_split::partition::all, states);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_set_device(secondary);
    const auto worker = c.stream;
    CUDA_CHECK(cudaStreamWaitEvent(worker, c.source_ready, 0));
    char * keys = mirror->data;
    char * values = keys + mirror->bytes/2;
    refresh(k->data, keys, mirror->keys, active.end, pitch, worker);
    refresh(v->data, values, mirror->vals, active.end, pitch, worker);
    CUDA_CHECK(cudaMemcpyAsync(c.workspace, c.host, copy_bytes, cudaMemcpyHostToDevice, worker));
    source remote{keys, values, reinterpret_cast<const int *>(c.workspace+ids_offset), {}, {}, {}};
    remote.peer_begin = active.begin;
    remote.peer_end = active.end;
    remote.peer_only = true;
    remote.base_row = mirror->keys.allocation.begin;
    auto query = in;
    query.q = c.workspace;
    query.tree_mask = reinterpret_cast<const int32_t *>(c.workspace+descriptor_offset);
    auto * remote_states = reinterpret_cast<float *>(c.workspace+input_bytes);
    auto * reduced = remote_states + remote_slots*max_output_rows*state_width;
    attention<false,8,false,false,true><<<dim3(secondary_slots, in.queries/8, 2), dim3(32,8), 0, worker>>>(
        remote, query, pages, muse38j_split::partition::all, remote_states);
    CUDA_CHECK(cudaGetLastError());
    collapse<<<output_rows,128,0,worker>>>(remote_states, reduced, secondary_slots);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(c.host+input_bytes, reduced, local_state_bytes, cudaMemcpyDeviceToHost, worker));
    CUDA_CHECK(cudaEventRecord(c.remote_ready, worker));

    ggml_cuda_set_device(0);
    CUDA_CHECK(cudaStreamWaitEvent(main, c.remote_ready, 0));
    CUDA_CHECK(cudaMemcpyAsync(states+size_t(slots)*words, c.host+input_bytes, local_state_bytes, cudaMemcpyHostToDevice, main));
    muse38j_split::launch_merge(ctx, dst, states, slots+1);
    CUDA_CHECK(cudaEventRecord(c.complete, main));
    c.in_use = true;
    static thread_local bool announced[2] = {};
    auto & reported = announced[in.queries == 16];
    if (!reported) {
        GGML_LOG_INFO("Muse 38l secondary historical KV active width=%d rows=%d..%d reserved=%.2f MiB on CUDA%d\n",
            in.queries, active.begin, active.end, double(mirror->bytes)/mib, secondary);
        reported = true;
    }
    validate_output(ctx, dst, src, in, pages, slots, active, states);
    return true;
}

} // namespace muse38l_kv

