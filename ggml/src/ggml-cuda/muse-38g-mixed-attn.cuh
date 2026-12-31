#pragma once

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "muse-38g-mixed.cuh"

namespace muse_38g_mixed {

constexpr int compensation_pad = 256;

inline bool supported_kv_shape(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_Q4_0 && t->ne[0] == columns / 2 &&
        t->ne[1] > min_context && t->ne[1] <= max_context && t->ne[2] == 2 && t->ne[3] == 1 &&
        t->nb[0] == sizeof(block_q4_0) && t->nb[1] == columns / QK4_0 * sizeof(block_q4_0) &&
        t->nb[2] * 2 == t->nb[1] && t->view_offs == 0;
}

inline size_t workspace(const ggml_tensor * dst, int selected_rows) {
    if (!enabled() || std::getenv("MUSE_LC_VALIDATE") || dst->src[5] ||
            !supported_kv_shape(dst->src[1]) || !supported_kv_shape(dst->src[2])) {
        return 0;
    }
    if (selected_rows <= 0) return 0;
    const int pad = muse38g::enabled("MUSE_38G_COMPENSATE") ? compensation_pad : 0;
    return size_t(std::min(selected_rows, max_selected) + pad) * 2 * columns * sizeof(half);
}

static __global__ void materialize(half * dest, const block_q4_0 * keys, const block_q4_0 * values,
        view key_ring, view value_ring, const int * page_ids, int selected, int rows, int width) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    const int group = blockIdx.y;
    int key_slot = 0, value_slot = 0;
    bool hot = false;
    if (row < selected) {
        const int page = page_ids[group * (selected/page_rows) + row/page_rows];
        if (page >= 0 && page < max_context/page_rows) {
            const int physical = page * page_rows + row%page_rows;
            key_slot = physical % key_ring.capacity;
            value_slot = physical % value_ring.capacity;
            hot = key_ring.tags[key_slot] == physical && value_ring.tags[value_slot] == physical;
        }
    }

    const size_t compact_row = size_t(group) * rows + row;
    for (int v = 0; v < 2; ++v) {
        half * out = dest + (size_t(v) * gridDim.y * rows + compact_row) * width;
        if (hot) {
            const auto & ring = v ? value_ring : key_ring;
            const int slot = v ? value_slot : key_slot;
            out[col] = ring.data[size_t(slot) * columns + group * width + col];
        } else {
            const auto * blocks = v ? values : keys;
            const auto & block = blocks[compact_row * (width/QK4_0) + col/QK4_0];
            const int in_block = col % QK4_0;
            const int nibbles = block.qs[in_block % (QK4_0 / 2)];
            const int q = (in_block < QK4_0 / 2 ? nibbles & 15 : nibbles >> 4) - 8;
            out[col] = __float2half_rn(float(q) * __half2float(block.d));
        }
    }
}

} // namespace muse_38g_mixed

static bool muse_38g_mixed_attention(ggml_backend_cuda_context & ctx, ggml_tensor * op,
        const ggml_tensor * src_k, const ggml_tensor * src_v, const int * ids, int selected, void * scratch) {
    using namespace muse_38g_mixed;
    if (!enabled() || muse_lc_reference || !scratch || !ids || ctx.device != 0 ||
            selected <= 0 || selected > max_selected || selected % page_rows ||
            !supported_kv_shape(src_k) || !supported_kv_shape(src_v) ||
            !mapped(src_k) || !mapped(src_v) || !op->src[3] || op->src[5] ||
            !eager_stream(ctx.stream())) {
        return false;
    }

    auto k = *op->src[1];
    auto v = *op->src[2];
    const int groups = int(k.ne[3]);
    if (groups != 1 && groups != 2) return false;
    const int width = columns/groups;
    const int rows = int(k.ne[1]);
    const int pad = muse38g::enabled("MUSE_38G_COMPENSATE") ? compensation_pad : 0;
    if (rows < selected || rows > selected + pad) return false;
    for (const auto * tensor : {&k, &v}) {
        if (tensor->type != GGML_TYPE_Q4_0 || tensor->ne[0] != columns/2 || tensor->ne[1] != rows ||
                tensor->ne[2] != 2/groups || tensor->ne[3] != groups ||
                tensor->nb[1] != ggml_row_size(GGML_TYPE_Q4_0, width) ||
                tensor->nb[3] != size_t(rows) * tensor->nb[1]) return false;
    }

    const auto key_ring = get(src_k->data, ctx);
    const auto value_ring = get(src_v->data, ctx);
    if (!key_ring.data || !value_ring.data) return false;

    auto * packed = static_cast<half *>(scratch);
    materialize<<<dim3(rows, groups), width, 0, ctx.stream()>>>(packed, static_cast<const block_q4_0 *>(k.data),
        static_cast<const block_q4_0 *>(v.data), key_ring, value_ring, ids, selected, rows, width);
    CUDA_CHECK(cudaGetLastError());

    for (auto * tensor : {&k, &v}) {
        tensor->type = GGML_TYPE_F16;
        tensor->nb[0] = sizeof(half);
        tensor->nb[1] = width * sizeof(half);
        tensor->nb[3] = size_t(rows) * tensor->nb[1];
        tensor->nb[2] = groups == 1 ? (columns / 2) * sizeof(half) : tensor->nb[3];
        tensor->data = packed + (tensor == &v ? size_t(rows) * columns : 0);
    }

    auto mixed = *op;
    mixed.src[1] = &k;
    mixed.src[2] = &v;
    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<128,128,8,GGML_TYPE_F16,GGML_TYPE_F16>(ctx, &mixed);
    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) GGML_LOG_INFO("Muse 38g mixed KV attention uses original F16 hot rows and Q4 cold rows\n");
    return true;
}
#endif
