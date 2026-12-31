#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "muse-kv-pack.cuh"
#include "muse-recent.cuh"
#include "../muse-38j-mask.h"
#include "../muse-38kn-question.h"
#include <cub/block/block_reduce.cuh>
#include <mma.h>
#include <math_constants.h>
#include <cmath>
#include <vector>

namespace muse_observe {

constexpr int page_rows = 256;
constexpr int matrix = 16;
constexpr int warps = 4;
constexpr int max_queries = 8;
constexpr int max_tiles = 16;
constexpr size_t max_scratch = 16u << 20;

// The asynchronous copy queue owns this K strip until its ready event.
// Page ownership follows the strip containing the first row. A straddling
// page reads only its trailing rows from the original key view.
struct strip {
    const char * data;
    int parts;
    int index;
    int rows;
    int tile;
};

struct layout {
    strip staged;
    const char * q;
    const char * k;
    const half * mask;
    const int32_t * tree_mask;
    muse_lc_recent_range hot;
    size_t query_stride;
    size_t query_head_stride;
    size_t key_stride;
    size_t key_head_stride;
    int mask_stride;
    int tree_width;
    int query_start;
    int queries;
    int heads_per_group;
    int tiles;
    int pages;
    float scale;
    float softcap;
    float max_bias;
    float base0;
    float base1;
    int heads_pow2;
    muse38kn::question::observed_rows observed;
};

static __device__ __forceinline__ int observed_query(layout a, int sample) {
    return a.observed.rows ? a.observed.query(sample) : a.query_start + sample;
}

static __global__ void prepare(half * out, layout a, int width) {
    const int column = blockIdx.x;
    const int group = blockIdx.y;
    const int cols = a.tiles*matrix;
    const float * in = nullptr;
    if (column < a.queries*a.heads_per_group) {
        const int q = observed_query(a, column/a.heads_per_group);
        const int head = group*a.heads_per_group + column%a.heads_per_group;
        in = reinterpret_cast<const float *>(a.q + size_t(q)*a.query_stride + size_t(head)*a.query_head_stride);
    }
    const half scale = __float2half_rn(a.scale);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[(group*cols + column)*width + i] = in ? __hmul(scale, __float2half_rn(in[i])) : __float2half_rn(0.0f);
    }
}

static __device__ __forceinline__ float2 merge(float2 a, float2 b) {
    if (b.y == 0.0f) return a;
    if (a.y == 0.0f) return b;
    const float m = fmaxf(a.x, b.x);
    return make_float2(m, a.y*expf(a.x-m) + b.y*expf(b.x-m));
}

// One block reads one page of one KV head and reuses each unpacked tile
// for every observed query and its GQA heads.
template<int width, int quant_bytes, bool from_strip = false, int tile_cap = max_tiles>
static __global__ void page_logits(layout a, const half * scaled, float * lse) {
#if __CUDA_ARCH__ >= 700
    namespace wmma = nvcuda::wmma;
    const int page = blockIdx.x;
    const int group = blockIdx.y;
    [[maybe_unused]] int lo = 0, hi = 0, offset = 0;
    if constexpr (from_strip) {
        const auto & u = a.staged;
        const int first = page*page_rows;
        const int tiles = a.pages*page_rows/u.tile;
        const int parts = max(1, u.parts);
        const int part = ((first/u.tile + 1)*parts - 1)/tiles;
        lo = part*tiles/parts*u.tile + u.index*u.rows;
        hi = min(lo+u.rows, (part+1)*tiles/parts*u.tile);
        if (first < lo || first >= hi) return;
        offset = part*u.rows;
    }
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int col = lane%matrix;
    const int local_rows = matrix/2;
    const int half_rows = (lane/matrix)*local_rows;
    const int cols = a.tiles*matrix;
    __shared__ __align__(32) half keys[warps][matrix*width];
    __shared__ __align__(32) float logits[warps][matrix*matrix];
    __shared__ float2 warp_stats[warps][tile_cap*matrix];
    half * key_tile = keys[warp];
    float * logit_tile = logits[warp];
    float2 stats[tile_cap];
#pragma unroll
    for (int t = 0; t < tile_cap; ++t) stats[t] = make_float2(-CUDART_INF_F, 0.0f);

    const int start = page*page_rows + warp*matrix;
    const bool biased = a.max_bias > 0.0f;
    for (int first = start; first < start + page_rows; first += warps*matrix) {
        for (int chunk = lane; chunk < matrix*(width/8); chunk += 32) {
            const int elem = chunk%(width/8);
            const int row = first + chunk/(width/8);
            const char * key = muse_lc_recent_row(a.hot, a.k, row, a.key_stride);
            if constexpr (from_strip) {
                if (row < hi) key = a.staged.data + size_t(offset + row - lo)*a.key_stride;
            }
            key += size_t(group)*a.key_head_stride;
            uint4 packed;
            if constexpr (quant_bytes == 0) {
                packed = reinterpret_cast<const uint4 *>(key)[elem];
            } else {
                using block = muse_kv_block<quant_bytes>;
                packed = muse_kv_expand8(reinterpret_cast<const block *>(key)[elem/4], elem%4);
            }
            reinterpret_cast<uint4 *>(key_tile)[chunk] = packed;
        }
        __syncwarp();

        for (int t = 0; t < a.tiles; ++t) {
            wmma::fragment<wmma::accumulator, matrix, matrix, matrix, float> result;
            wmma::fill_fragment(result, 0.0f);
            const half * query_tile = scaled + (group*cols + t*matrix)*width;
#pragma unroll
            for (int inner = 0; inner < width; inner += matrix) {
                wmma::fragment<wmma::matrix_a, matrix, matrix, matrix, half, wmma::row_major> k;
                wmma::fragment<wmma::matrix_b, matrix, matrix, matrix, half, wmma::col_major> q;
                wmma::load_matrix_sync(k, key_tile + inner, width);
                wmma::load_matrix_sync(q, query_tile + inner, width);
                wmma::mma_sync(result, k, q, result);
            }
            wmma::store_matrix_sync(logit_tile, result, matrix, wmma::mem_row_major);
            __syncwarp();
            const int local_col = t*matrix + col;
            if (local_col < a.queries*a.heads_per_group) {
                const int q = observed_query(a, local_col/a.heads_per_group);
                const int head = group*a.heads_per_group + local_col%a.heads_per_group;
                const float slope = biased ? get_alibi_slope(a.max_bias, head, a.heads_pow2, a.base0, a.base1) : 1.0f;
                const half * mask = a.mask ? a.mask + size_t(q)*a.mask_stride + first + half_rows : nullptr;
                float vals[local_rows];
                float maximum = -CUDART_INF_F;
#pragma unroll
                for (int i = 0; i < local_rows; ++i) {
                    float val = logit_tile[(half_rows+i)*matrix + col];
                    if (a.softcap != 0.0f) val = a.softcap*tanhf(val);
                    const half bias = mask ? mask[i] : __ushort_as_half(
                            muse38j::tree_mask_bits(a.tree_mask, a.tree_width, first + half_rows + i, q));
                    val += slope*__half2float(bias);
                    vals[i] = val;
                    maximum = fmaxf(maximum, val);
                }
                if (isfinite(maximum)) {
                    float sum = 0.0f;
#pragma unroll
                    for (int i = 0; i < local_rows; ++i) sum += expf(vals[i]-maximum);
                    stats[t] = merge(stats[t], make_float2(maximum, sum));
                }
            }
            __syncwarp();
        }
    }
    for (int t = 0; t < a.tiles; ++t) {
        const float2 own = stats[t];
        const float2 other = make_float2(__shfl_xor_sync(0xffffffffu, own.x, matrix),
                                        __shfl_xor_sync(0xffffffffu, own.y, matrix));
        if (lane < matrix) warp_stats[warp][t*matrix+col] = merge(own, other);
    }
    __syncthreads();
    for (int c = warp*32+lane; c < a.queries*a.heads_per_group; c += warps*32) {
        float2 total = warp_stats[0][c];
#pragma unroll
        for (int w = 1; w < warps; ++w) total = merge(total, warp_stats[w][c]);
        const int column = group*a.queries*a.heads_per_group + c;
        lse[size_t(column)*a.pages + page] = total.y > 0.0f ? total.x+logf(total.y) : -CUDART_INF_F;
    }
#else
    GGML_UNUSED_VARS(a, scaled, lse);
#endif
}

struct maximum_lse {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

static __global__ void normalizer(const float * page_lse, float * totals, int pages) {
    using reduce = cub::BlockReduce<float, 256>;
    __shared__ typename reduce::TempStorage workspace;
    __shared__ float max_lse;
    const float * column = page_lse + size_t(blockIdx.x)*pages;
    float m = -CUDART_INF_F;
    for (int i = threadIdx.x; i < pages; i += blockDim.x) m = fmaxf(m, column[i]);
    m = reduce(workspace).Reduce(m, maximum_lse{});
    if (threadIdx.x == 0) max_lse = m;
    __syncthreads();
    if (!isfinite(max_lse)) {
        if (threadIdx.x == 0) totals[blockIdx.x] = -CUDART_INF_F;
        return;
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < pages; i += blockDim.x) sum += expf(column[i]-max_lse);
    sum = reduce(workspace).Sum(sum);
    if (threadIdx.x == 0) totals[blockIdx.x] = max_lse + logf(sum);
}

template<bool peak>
static __global__ void add_mass(float * mass, const float * page_lse, const float * totals, int cols, int pages) {
    const int page = blockIdx.x*blockDim.x + threadIdx.x;
    if (page >= pages) return;
    float acc = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const float total = totals[col];
        if (isfinite(total)) {
            const float p = expf(page_lse[size_t(col)*pages+page]-total);
            if constexpr (peak) acc = fmaxf(acc, p);
            else acc += p;
        }
    }
    mass[page] += peak ? acc : acc/cols;
}

// Preserve the accumulation order and the maximum or mean of each old tile.
template<bool peak>
static __global__ void add_grouped_mass(float * mass, const float * page_lse, const float * totals,
        layout a, int key_heads) {
    const int page = blockIdx.x*blockDim.x + threadIdx.x;
    if (page >= a.pages) return;
    const int heads_per_group = a.heads_per_group;
    const int group_stride = a.queries*heads_per_group;
    float sum = mass[page];
    for (int group = 0; group < a.observed.groups(); ++group) {
        const int base = group*a.observed.keep*heads_per_group;
        const int width = a.observed.group_size(group)*heads_per_group;
        float current = 0.0f;
        for (int h = 0; h < key_heads; ++h) {
            for (int i = 0; i < width; ++i) {
                const int col = h*group_stride + base + i;
                const float total = totals[col];
                if (isfinite(total)) {
                    const float p = expf(page_lse[size_t(col)*a.pages + page]-total);
                    if constexpr (peak) current = fmaxf(current, p);
                    else current += p;
                }
            }
        }
        sum += peak ? current : current/(width*key_heads);
    }
    mass[page] = sum;
}

template<int width>
static void launch(layout a, ggml_type type, int key_heads, const half * q, float * lse, cudaStream_t stream) {
    const dim3 grid(a.pages, key_heads);
    const dim3 block(32, warps);
    if constexpr (width == 128) {
        if (a.observed.rows && type == GGML_TYPE_Q4_0) {
            page_logits<width,16,false,muse38kn::question::wide><<<grid, block, 0, stream>>>(a, q, lse);
            return;
        }
    }
    if (type == GGML_TYPE_Q4_0) {
        page_logits<width,16><<<grid, block, 0, stream>>>(a, q, lse);
    } else if (type == GGML_TYPE_Q8_0) {
        page_logits<width,32><<<grid, block, 0, stream>>>(a, q, lse);
    } else {
        page_logits<width,0><<<grid, block, 0, stream>>>(a, q, lse);
    }
}

struct stage_job {
    layout geometry;
    const ggml_tensor * key;
    const half * scaled;
    float * lse;
    int next = 0;
    bool finished = false;
};

static thread_local stage_job * active = nullptr;
struct scope {
    explicit scope(stage_job * job) { active = job; }
    ~scope() { active = nullptr; }
    scope(const scope &)=delete;
    scope & operator=(const scope &)=delete;
};

// The producer queues this work after its copies and before the ready
// event. The compute stream already waits for that event for every pass.
static void stage(const ggml_tensor * key, strip slice, int total, cudaStream_t stream) {
    if (!active || active->key != key || active->finished || slice.index != active->next) return;
    layout a = active->geometry;
    const int n = a.pages*page_rows;
    if (!slice.data || slice.tile <= 0 || n%slice.tile || slice.rows < 1 ||
            slice.rows%slice.tile || total < 1 || slice.index >= total) return;
    const int tiles = n/slice.tile;
    const int parts = std::max(1, slice.parts);
    if (parts > tiles || int64_t(parts)*tiles > INT_MAX ||
            int64_t(total)*slice.rows > INT_MAX - n ||
            int64_t(total)*slice.rows < ((tiles+parts-1)/parts)*slice.tile) return;
    a.staged = slice;
    const dim3 grid(a.pages, key->ne[2]);
    const dim3 block(32, warps);
    if (a.observed.rows) {
        page_logits<128,16,true,muse38kn::question::wide><<<grid, block, 0, stream>>>(a, active->scaled, active->lse);
    } else if (key->type == GGML_TYPE_Q4_0) {
        page_logits<128,16,true><<<grid, block, 0, stream>>>(a, active->scaled, active->lse);
    } else {
        page_logits<128,32,true><<<grid, block, 0, stream>>>(a, active->scaled, active->lse);
    }
    CUDA_CHECK(cudaGetLastError());
    ++active->next;
    active->finished = active->next == total;
}

using direct_fn = void (*)(ggml_backend_cuda_context &, ggml_tensor *);

static bool collect(ggml_backend_cuda_context & ctx, ggml_tensor * op, float * mass,
        direct_fn direct = nullptr, bool * handled = nullptr, bool first_committed = false) {
    const ggml_tensor * q = op->src[0], * k = op->src[1], * mask = op->src[3];
    const ggml_tensor * tree = first_committed && op->op_params[10] == muse38j::tree_mask_flag ? op->src[9] : nullptr;
    const bool valid_tree = tree && q && !mask && tree->data && tree->type == GGML_TYPE_I32 &&
            (q->ne[1] == 8 || q->ne[1] == 16) && ggml_nelements(tree) == muse38j::tree_mask_words(int(q->ne[1])) &&
            ggml_is_contiguous(tree);
    const bool valid_mask = mask && q && k && !tree && mask->data && mask->type == GGML_TYPE_F16 &&
            mask->ne[0] == k->ne[1] && mask->ne[1] >= q->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1 &&
            mask->nb[0] == sizeof(half) && (uintptr_t(mask->data)|mask->nb[1])%sizeof(half) == 0 &&
            mask->nb[1]/sizeof(half) <= INT_MAX;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool wide = !first_committed && q && k && q->ne[1] > max_queries && muse38kn::enabled(21) &&
            cc == GGML_CUDA_CC_AMPERE_GA10X && k->type == GGML_TYPE_Q4_0 && q->ne[0] == 128 &&
            q->ne[2] == 32 && k->ne[2] == 2;
    if (!mass || !GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < 700 ||
        !q || !k || !q->data || !k->data || (!valid_mask && !valid_tree) ||
        q->type != GGML_TYPE_F32 || q->ne[3] != 1 || k->ne[3] != 1 || q->ne[0] != k->ne[0] ||
        q->ne[1] < 1 || q->ne[1] > (first_committed ? 64 : wide ? muse38kn::question::wide : max_queries) || q->ne[2] < 1 || q->ne[2] > 256 ||
        k->ne[2] < 1 || q->ne[2]%k->ne[2] || q->ne[2]/k->ne[2] > 32 ||
        k->ne[0] < 32 || k->ne[0] > 256 || k->ne[0]%32 ||
        k->ne[1] < page_rows || k->ne[1] > 1048576 || k->ne[1]%page_rows ||
        (k->type != GGML_TYPE_Q4_0 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_F16) ||
        q->nb[0] != sizeof(float) || (uintptr_t(q->data)|q->nb[1]|q->nb[2])%sizeof(float) ||
        k->nb[0] != ggml_type_size(k->type) ||
        (uintptr_t(k->data)|k->nb[1]|k->nb[2])%(k->type == GGML_TYPE_F16 ? 16 : 2) ||
        op->src[4] || op->src[5] || op->src[6] || op->src[7]) {
        return false;
    }
    layout a = {};
    std::memcpy(&a.scale,    op->op_params,     sizeof(float));
    std::memcpy(&a.max_bias, op->op_params + 1, sizeof(float));
    std::memcpy(&a.softcap,  op->op_params + 2, sizeof(float));
    if (!std::isfinite(a.scale) || !std::isfinite(a.max_bias) || !std::isfinite(a.softcap) ||
        a.max_bias < 0.0f || a.softcap < 0.0f) return false;
    if (a.softcap != 0.0f) a.scale /= a.softcap;
    if (!std::isfinite(a.scale) || std::abs(a.scale) > 65504.0f) return false;
    a.q = static_cast<const char *>(q->data);
    a.k = static_cast<const char *>(k->data);
    a.mask = mask ? static_cast<const half *>(mask->data) : nullptr;
    a.tree_mask = tree ? static_cast<const int32_t *>(tree->data) : nullptr;
    a.tree_width = tree ? int(q->ne[1]) : 0;
    a.hot = muse_lc_recent_view(k);
    a.query_stride = q->nb[1];
    a.query_head_stride = q->nb[2];
    a.key_stride = k->nb[1];
    a.key_head_stride = k->nb[2];
    a.mask_stride = mask ? int(mask->nb[1]/sizeof(half)) : 0;
    a.heads_per_group = int(q->ne[2]/k->ne[2]);
    a.pages = int(k->ne[1]/page_rows);
    static const int requested_rows = [] {
        const char * value = std::getenv("MUSE_LC_38C_OBSERVE_ROWS");
        return value ? std::clamp(std::atoi(value), 1, max_queries) : max_queries;
    }();
    const int measured_rows = int(max_scratch/(size_t(a.pages)*q->ne[2]*sizeof(float)));
    if (wide) {
        a.observed = muse38kn::question::observe(int(q->ne[1]), requested_rows);
        a.queries = a.observed.count();
    } else {
        a.queries = std::min({int(q->ne[1]), first_committed ? 1 : requested_rows, measured_rows});
        a.query_start = first_committed ? 0 : int(q->ne[1]) - a.queries;
    }
    if (a.queries == 0 || a.queries > measured_rows) return false;
    a.tiles = (a.queries*a.heads_per_group + matrix - 1)/matrix;
    if (a.tiles > (wide ? muse38kn::question::wide : max_tiles)) return false;
    a.heads_pow2 = 1;
    while ((2*a.heads_pow2) <= q->ne[2]) a.heads_pow2 *= 2;
    a.base0 = std::exp2(-a.max_bias/a.heads_pow2);
    a.base1 = std::exp2(-(a.max_bias/2.0f)/a.heads_pow2);
    const int width = int(q->ne[0]);
    const int columns = a.queries*int(q->ne[2]);
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<half> queries(ctx.pool(), size_t(k->ne[2])*a.tiles*matrix*width);
    ggml_cuda_pool_alloc<float> page_lse(ctx.pool(), size_t(columns)*a.pages);
    ggml_cuda_pool_alloc<float> norm_lse(ctx.pool(), columns);
    prepare<<<dim3(a.tiles*matrix, k->ne[2]), 128, 0, stream>>>(queries.get(), a, width);
    CUDA_CHECK(cudaGetLastError());
    bool reused = false;
    static const bool reuse = [] {
        const char * s = std::getenv("MUSE_LC_38C_REUSE");
        return s && std::strcmp(s, "1") == 0;
    }();
    if ((reuse || first_committed) && handled && direct && !active && width == 128 &&
            (k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_Q8_0)) {
        stage_job job{a, k, queries.get(), page_lse.get()};
        scope bind(&job);
        direct(ctx, op);
        *handled = true;
        reused = job.finished;
        if (reused) {
            static thread_local bool noted = false;
            if (!noted) {
                GGML_LOG_INFO("Dense attention sharing staged keys, width=%lld passes=%d\n", (long long)k->ne[1], job.next);
                noted = true;
            }
        }
    }
    // No staged copy, or an incompatible planner: collect from the mapped
    // view. All attention passes have already joined the compute stream.
    if (!reused) {
        switch (width) {
            case  32: launch< 32>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            case  64: launch< 64>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            case  96: launch< 96>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            case 128: launch<128>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            case 160: launch<160>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            case 192: launch<192>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            case 224: launch<224>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            case 256: launch<256>(a, k->type, k->ne[2], queries.get(), page_lse.get(), stream); break;
            default: GGML_ABORT("Unsupported observation width");
        }
    }
    CUDA_CHECK(cudaGetLastError());
    normalizer<<<columns, 256, 0, stream>>>(page_lse.get(), norm_lse.get(), a.pages);
    CUDA_CHECK(cudaGetLastError());
    static const bool peak = [] {
        const char * value = std::getenv("MUSE_LC_38C_EVIDENCE_MAX");
        return value && std::strcmp(value, "1") == 0;
    }();
    const bool check_wide = wide && muse38kn::validate();
    static thread_local bool checked_wide = false;
    ggml_cuda_pool_alloc<float> wide_reference(ctx.pool());
    if (check_wide && !checked_wide) {
        wide_reference.alloc(a.pages);
        CUDA_CHECK(cudaMemcpyAsync(wide_reference.get(), mass, a.pages*sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    if (wide) {
        if (peak) {
            add_grouped_mass<true><<<(a.pages+127)/128, 128, 0, stream>>>(mass, page_lse.get(), norm_lse.get(), a, int(k->ne[2]));
        } else {
            add_grouped_mass<false><<<(a.pages+127)/128, 128, 0, stream>>>(mass, page_lse.get(), norm_lse.get(), a, int(k->ne[2]));
        }
    } else if (peak && !first_committed) {
        add_mass<true><<<(a.pages+127)/128, 128, 0, stream>>>(mass, page_lse.get(), norm_lse.get(), columns, a.pages);
    } else {
        add_mass<false><<<(a.pages+127)/128, 128, 0, stream>>>(mass, page_lse.get(), norm_lse.get(), columns, a.pages);
    }
    CUDA_CHECK(cudaGetLastError());
    if (wide_reference.get()) {
        // Compare against separate legacy observation tiles on the same masks.
        ggml_tensor query_tile = *q, mask_tile = *mask, operation = *op;
        operation.src[0] = &query_tile;
        operation.src[3] = &mask_tile;
        for (int i = 0; i < q->ne[1]; i += max_queries) {
            query_tile.data = static_cast<char *>(q->data) + size_t(i)*q->nb[1];
            mask_tile.data = static_cast<char *>(mask->data) + size_t(i)*mask->nb[1];
            query_tile.ne[1] = mask_tile.ne[1] = std::min<int64_t>(max_queries, q->ne[1] - i);
            GGML_ASSERT(collect(ctx, &operation, wide_reference.get()));
        }
        std::vector<float> reference(a.pages), actual(a.pages);
        CUDA_CHECK(cudaMemcpyAsync(reference.data(), wide_reference.get(), a.pages*sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(actual.data(), mass, a.pages*sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float error = 0.f;
        for (int i = 0; i < a.pages; ++i) {
            const float delta = std::abs(reference[i] - actual[i]);
            GGML_ASSERT(std::isfinite(delta));
            error = std::max(error, delta);
        }
        GGML_LOG_INFO("Muse 38k-next question evidence parity width=%lld pages=%d peak=%.8g\n",
                (long long)q->ne[1], a.pages, double(error));
        GGML_ASSERT(error <= 2.e-4f);
        checked_wide = true;
    }
    return true;
}

} // namespace muse_observe
#endif



