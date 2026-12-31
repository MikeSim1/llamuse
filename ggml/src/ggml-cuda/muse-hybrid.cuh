#pragma once

#if defined(_MSC_VER) && defined(_M_X64) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "muse-hybrid-cpu.cuh"

namespace muse_hybrid_cuda {

using muse_hybrid_cpu::partial;

struct pinned_workspace {
    char * bytes = nullptr;
    size_t capacity = 0;
    cudaEvent_t uploaded = nullptr;

    ~pinned_workspace() {
        if (uploaded) {
            (void) cudaEventSynchronize(uploaded);
            (void) cudaEventDestroy(uploaded);
        }
        if (bytes) {
            (void) cudaFreeHost(bytes);
        }
    }

    bool reserve(size_t size) {
        if (uploaded) {
            CUDA_CHECK(cudaEventSynchronize(uploaded));
        }
        if (capacity >= size) {
            return true;
        }
        char * candidate = nullptr;
        if (cudaMallocHost(&candidate, size) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (bytes) {
            CUDA_CHECK(cudaFreeHost(bytes));
        }
        bytes = candidate;
        capacity = size;
        return true;
    }

    void record_upload(cudaStream_t stream) {
        if (!uploaded) {
            CUDA_CHECK(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(uploaded, stream));
    }
};

static __global__ void trim_tree_map(
        const int * src, int * dest, int n, int old_n, int first) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int group = blockIdx.y;
    if (row < n) {
        dest[group*n+row] = src[group*old_n+row+first]-first;
    }
}

// CPU values are unnormalized numerators. The GPU tensor contains normalized
// values, so recover its numerator at the same maximum before summing.
static __global__ void merge(float * gpu, const float2 * gpu_meta,
        const partial * cpu, int columns) {
    const int row = blockIdx.x;
    const int d = threadIdx.x;
    const float2 gpu_ms = gpu_meta[row];

    float max_score = gpu_ms.y > 0.0f ? gpu_ms.x : -FLT_MAX;
    for (int p = 0; p < muse_hybrid_cpu::parts; ++p) {
        const partial & entry = cpu[p*columns+row];
        if (entry.s > 0.0f) {
            max_score = fmaxf(max_score, entry.m);
        }
    }
    if (max_score == -FLT_MAX) {
        return;
    }

    const float gpu_weight = gpu_ms.y > 0.0f ? expf(gpu_ms.x-max_score)*gpu_ms.y : 0.0f;
    const int index = row*muse_hybrid_cpu::head_size+d;
    float den = gpu_weight;
    float num = gpu_weight > 0.0f ? gpu_weight*gpu[index] : 0.0f;
    for (int p = 0; p < muse_hybrid_cpu::parts; ++p) {
        const partial & entry = cpu[p*columns+row];
        if (entry.s > 0.0f) {
            const float w = expf(entry.m-max_score);
            den += w*entry.s;
            num += w*entry.v[d];
        }
    }
    gpu[index] = num/den;
}

static bool mapped(const ggml_tensor & t) {
    if (!t.buffer || std::strcmp(ggml_backend_buffer_name(t.buffer), "CUDA0_Mapped_KV") != 0) {
        return false;
    }
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, t.data) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == t.data && attr.hostPointer == t.data;
}

static int setting() {
    static const int value = [] {
        const char * s = std::getenv("MUSE_LC_CPU");
        if (!s) {
            return 0;
        }
        const long v = std::strtol(s, nullptr, 10);
        return int(std::max(0L, std::min(v, 262144L)));
    }();
    return value;
}

static bool run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int row_align = FATTN_KQ_STRIDE;
    const int requested = setting();
    if (requested < row_align || muse_kv_direct_mode() != 10 ||
        !muse_hybrid_cpu::available() || !muse_kv_direct_eligible(ctx.device, dst)) {
        return false;
    }
    const auto & q = *dst->src[0];
    const auto & k = *dst->src[1];
    const auto & v = *dst->src[2];
    const auto & mask = *dst->src[3];

    float scale, max_bias, softcap;
    std::memcpy(&scale, dst->op_params+0, sizeof(float));
    std::memcpy(&max_bias, dst->op_params+1, sizeof(float));
    std::memcpy(&softcap, dst->op_params+2, sizeof(float));
    if (q.ne[1] > 64 || q.ne[1] < 1 || q.nb[0] != sizeof(float) || max_bias != 0.0f || softcap != 0.0f ||
        mask.ne[2] != 1 || mask.ne[3] != 1 || mask.ne[1] != q.ne[1] || mask.nb[0] != sizeof(uint16_t) ||
        !mapped(k) || !mapped(v)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }

    const int old_n = int(k.ne[1]);
    // Direct mode 10 changes scratch strategy at 147456. A suffix must
    // fit the graph's original attention allocation.
    const int keep = old_n > 147456 ? 147456+row_align : 65536+row_align;
    auto trim = [&](int rows) { return std::max(0, (rows/row_align)*row_align); };
    int first = trim(std::min(requested, old_n-keep));
    if (!first) {
        return false;
    }

    const bool tree = ggml_cuda_fattn_is_muse_tree(dst);
    int32_t bounds_host[2]{};
    if (tree) {
        if (!dst->src[9]) {
            return false;
        }
        // The map is a permutation. Every column before the earliest
        // changed slot is identity for all branches and remains in RAM.
        CUDA_CHECK(cudaMemcpyAsync(bounds_host, dst->src[9]->data, sizeof(bounds_host), cudaMemcpyDefault, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (bounds_host[0] < 0 || bounds_host[0] > old_n || bounds_host[1] < 0 || bounds_host[1] > old_n) {
            return false;
        }
        first = trim(std::min(first, bounds_host[0]));
        if (!first) {
            return false;
        }
        bounds_host[0] -= first;
        bounds_host[1] = std::max(0, bounds_host[1]-first);
    }

    const int n = old_n-first;
    const int queries = int(q.ne[1]);
    const int columns = queries*muse_hybrid_cpu::heads;
    const int cpu_count = columns*muse_hybrid_cpu::parts;
    auto gpu_op = *dst;
    auto gpu_k = k;
    auto gpu_v = v;
    auto gpu_mask = mask;
    auto gpu_map = tree ? *dst->src[5] : ggml_tensor{};
    auto gpu_bounds = tree ? *dst->src[9] : ggml_tensor{};
    for (auto * tensor : { &gpu_k, &gpu_v }) {
        tensor->data = static_cast<char *>(tensor->data)+size_t(first)*tensor->nb[1];
        tensor->ne[1] = n;
        tensor->view_src = nullptr;
        tensor->view_offs = 0;
    }
    gpu_mask.data = static_cast<char *>(mask.data)+size_t(first)*mask.nb[0];
    gpu_mask.ne[0] = n;
    gpu_op.op_params[14] = 0x4d484b56;
    gpu_op.src[1] = &gpu_k;
    gpu_op.src[2] = &gpu_v;
    gpu_op.src[3] = &gpu_mask;
    if (tree) {
        gpu_map.ne[0] = n;
        gpu_map.nb[1] = size_t(n)*sizeof(int32_t);
        gpu_map.nb[2] = gpu_map.nb[3] = gpu_map.nb[1]*gpu_map.ne[1];
        gpu_op.src[5] = &gpu_map;
        gpu_op.src[9] = &gpu_bounds;
    }
    if (muse_kv_extra(&gpu_op) > muse_kv_extra(dst)) {
        return false;
    }
    if (!muse_kv_direct_eligible(ctx.device, &gpu_op)) {
        return false;
    }

    const size_t q_bytes = ggml_nbytes(&q);
    const size_t mask_start = GGML_PAD(q_bytes, 16);
    const size_t mask_bytes = size_t(first)*queries*sizeof(uint16_t);
    const size_t out_start = GGML_PAD(mask_start+mask_bytes, 16);
    static thread_local pinned_workspace scratch;
    if (!scratch.reserve(out_start+sizeof(partial)*cpu_count)) {
        return false;
    }
    char * host_q = scratch.bytes;
    auto * host_mask = reinterpret_cast<uint16_t *>(scratch.bytes+mask_start);
    auto * host_out = reinterpret_cast<partial *>(scratch.bytes+out_start);

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<int> map_device(pool);
    ggml_cuda_pool_alloc<int> bounds_device(pool);

    if (tree) {
        map_device.alloc(size_t(n)*gpu_map.ne[1]);
        bounds_device.alloc(2);
        trim_tree_map<<<dim3((n+255)/256, gpu_map.ne[1]), 256, 0, stream>>>(
                static_cast<const int *>(dst->src[5]->data), map_device.ptr, n, old_n, first);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(bounds_device.ptr, bounds_host, sizeof(bounds_host), cudaMemcpyDefault, stream));
        gpu_map.data = map_device.ptr;
        gpu_bounds.data = bounds_device.ptr;
    }

    CUDA_CHECK(cudaMemcpyAsync(host_q, q.data, q_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpy2DAsync(host_mask, size_t(first)*sizeof(uint16_t), mask.data, mask.nb[1],
                size_t(first)*sizeof(uint16_t), queries, cudaMemcpyDefault, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    ggml_cuda_pool_alloc<float2> gpu_meta(pool, columns);
    ggml_cuda_pool_alloc<partial> cpu_device(pool, cpu_count);
    CUDA_CHECK(cudaMemsetAsync(gpu_meta.ptr, 0, sizeof(float2)*columns, stream));
    std::memcpy(gpu_op.op_params+12, &gpu_meta.ptr, sizeof(gpu_meta.ptr));
    const bool compacted = muse_lc::compact(ctx, dst, &gpu_op, first);
    if (!compacted) muse_kv_direct(ctx, &gpu_op);

    const muse_hybrid_cpu::input in{
        static_cast<const char *>(k.data), static_cast<const char *>(v.data), host_q, host_mask,
        k.nb[1], v.nb[1], k.nb[2], v.nb[2], q.nb[1], q.nb[2],
        first, queries, k.type == GGML_TYPE_Q4_0 ? 16 : 32, scale, host_out};
    muse_hybrid_cpu::run(in);

    CUDA_CHECK(cudaMemcpyAsync(cpu_device.ptr, host_out, sizeof(partial)*cpu_count, cudaMemcpyHostToDevice, stream));
    scratch.record_upload(stream);
    merge<<<columns, muse_hybrid_cpu::head_size, 0, stream>>>(
            static_cast<float *>(dst->data), gpu_meta.ptr, cpu_device.ptr, columns);
    CUDA_CHECK(cudaGetLastError());

    static thread_local bool logged[2]{};
    const bool prefill = queries > 8;
    if (!logged[prefill]) {
        GGML_LOG_INFO("Muse hybrid attention on CUDA%d, %d CPU prefix rows, %d GPU suffix rows, %d queries\n",
                ctx.device, first, compacted ? muse_lc::budget(dst)-first : n, queries);
        logged[prefill] = true;
    }
    return true;
}

} // namespace muse_hybrid_cuda

static bool muse_hybrid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    return muse_hybrid_cuda::run(ctx, dst);
}

#else

static bool muse_hybrid(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif

