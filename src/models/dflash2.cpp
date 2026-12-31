#include "models.h"
#include "dflash2-shortlist.h"
#include "muse-38j-pool.h"
#include "muse-38j-pool-host.h"
#include "../../ggml/src/muse-38kn.h"
#include "../../ggml/src/muse-38kn-selector.h"
#include "../muse-38i-draft-mask.h"

#include <cmath>
#include <cstring>
#include <cstdlib>
#include <vector>

#include "llama-impl.h"
#include "ggml-backend.h"

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    // Muse's single sequence of eight tokens. Keep the native graph for all other shapes.
    static const bool fuse_conv = std::getenv("MUSE_DFCONV") != nullptr;
    if (fuse_conv && n_blocks == 1 && n_tokens == 8 && kernel_size == 2 && group_size == 16 &&
        hidden_size == 6656 && dynamic->ne[0] == 1664 && base->ne[0] == 6656 &&
        base->ne[1] == 2 && base->ne[2] == 2 && base->ne[3] == 1 &&
        ggml_is_matrix(hidden) && ggml_is_matrix(dynamic) && ggml_is_contiguous(base) &&
        hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32) {
        ggml_tensor * args[] = { hidden, dynamic, base };
        ggml_tensor * fused = ggml_custom_4d(ctx0, GGML_TYPE_F32, hidden_size, n_tokens, 1, 1,
                args, 3, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_muse_dflash_conv2"));
        fused->op_params[GGML_INTERNAL_OP_PARAMS] = side;
        return fused;
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeff_all = ggml_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tokens,
            coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        // Each token stores all taps. Read the selected tap with the token stride.
        ggml_tensor * weight = ggml_view_2d(ctx0, weight_all, hidden_size, n_tokens,
                weight_all->nb[3], tap * weight_all->nb[2]);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

namespace {

struct dflash2_selector_request {
    const llama_model * model = nullptr;
    const llama_context * target = nullptr;
    muse_shortlist::settings settings;
};

thread_local dflash2_selector_request dflash2_request;
thread_local dflash2_selector_request dflash2_pool_request;

class dflash2_pool_input final : public llm_graph_input_i {
public:
    dflash2_pool_input(const llama_model & model, const llama_context * target)
        : model(model), target(target), active(enabled()) {}

    bool enabled() const {
        return dflash2_pool_request.model == &model && dflash2_pool_request.target == target;
    }

    void set_input(const llama_ubatch *) override {
        if (!expand || !expand->buffer) return;
        auto * scratch = muse38i::draft::active_hint.second;
        const bool same_draft = scratch && llama_get_model(scratch) == &model && llama_get_ctx_other(scratch) == target;
        const int32_t allow = same_draft ? 0 : 1;
        ggml_backend_tensor_set(expand, &allow, 0, sizeof(allow));
    }
    bool can_reuse(const llm_graph_params &) override { return active == enabled(); }

    const llama_model & model;
    const llama_context * target;
    const bool active;
    ggml_tensor * expand = nullptr;
};

ggml_backend_t dflash2_backend_for_weight(
        ggml_backend_sched_t sched, const ggml_tensor * weight, bool direct_access = true) {
    if (!sched || !weight || !weight->buffer) {
        return nullptr;
    }
    auto * buft = ggml_backend_buffer_get_type(weight->buffer);
    auto * device = ggml_backend_buft_get_device(buft);
    if (!device || ggml_backend_buft_is_host(buft) || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return nullptr;
    }
    auto * base = ggml_backend_dev_buffer_type(device);
    if (direct_access && buft != base) {
        if (!muse38kn::enabled(12) || muse38kn::selector::table_index(weight->name) < 0) {
            return nullptr;
        }
        using find_selector_buft = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
        auto * reg = ggml_backend_dev_backend_reg(device);
        auto find = reinterpret_cast<find_selector_buft>(reg
                ? ggml_backend_reg_get_proc_address(reg, muse38kn::selector::buffer_symbol) : nullptr);
        if (!find || find(base) != buft) {
            return nullptr;
        }
    }
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto * backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == device) {
            return backend;
        }
    }
    return nullptr;
}

class dflash2_selector_input final : public llm_graph_input_i {
public:
    dflash2_selector_input(const llama_model & model, const llama_context * target)
        : model(model), target(target), active(enabled()) {}

    bool enabled() const {
        return dflash2_request.model == &model && dflash2_request.target == target && dflash2_request.settings.enabled();
    }

    void set_input(const llama_ubatch *) override {
        if (data) {
            const auto settings = enabled() ? dflash2_request.settings : muse_shortlist::settings{};
            ggml_backend_tensor_set(data, &settings, 0, sizeof(settings));
        }
    }

    bool can_reuse(const llm_graph_params &) override { return active == enabled(); }

    const llama_model & model;
    const llama_context * target;
    const bool active;
    ggml_tensor * data = nullptr;
};

void dflash2_sample_candidates(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * candidate_ids = dst->src[0];
    const auto * candidate_logits = dst->src[1];
    muse_shortlist::settings config;
    std::memcpy(&config, dst->src[2]->data, sizeof(config));
    GGML_ASSERT(ggml_is_contiguous(candidate_ids) && ggml_is_contiguous(candidate_logits));

    const int rows = static_cast<int>(dst->ne[1]);
    const int count = static_cast<int>(dst->ne[0] / 2);
    GGML_ASSERT(count == muse_shortlist::selected || count == muse_shortlist::width);
    for (int i = ith; i < rows; i += nth) {
        auto * output = static_cast<float *>(dst->data) + i * 2 * count;
        const auto * ids = static_cast<const std::int32_t *>(candidate_ids->data) + i * muse_shortlist::width;
        const auto * logits = static_cast<const float *>(candidate_logits->data) + i * muse_shortlist::width;
        muse_shortlist::choose(ids, logits, config, i, output, output + count, count);
    }
}

} // namespace

extern "C" LLAMA_API void muse_38e_set_selector(llama_context * ctx, uint64_t key, int pos, float temp, int keep);
extern "C" LLAMA_API void muse_38j_set_selector(llama_context * ctx, bool greedy);

extern "C" LLAMA_API void muse_38e_set_selector(llama_context * ctx, uint64_t key, int pos, float temp, int keep) {
    dflash2_request = ctx && pos >= 0 ? dflash2_selector_request{
        llama_get_model(ctx), llama_get_ctx_other(ctx), {key, static_cast<std::uint32_t>(pos), temp, keep}
    } : dflash2_selector_request{};
}

extern "C" LLAMA_API void muse_38j_set_selector(llama_context * ctx, bool greedy) {
    dflash2_pool_request = ctx && greedy && muse38j_pool::enabled() ? dflash2_selector_request{
        llama_get_model(ctx), llama_get_ctx_other(ctx), {}
    } : dflash2_selector_request{};
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    static const bool sampling_shortlist = [] {
        const char * value = std::getenv("MUSE_38E_SELECTOR");
        return value && std::strcmp(value, "1") == 0;
    }();
    dflash2_selector_input * selector = nullptr;
    if (sampling_shortlist && n_blocks == 1 && top_k == muse_shortlist::selected &&
            (n_tokens == 4 || n_tokens == 8 || n_tokens == 16) &&
            res->t_logits->ne[0] >= muse_shortlist::width && res->t_logits->ne[0] <= (1 << 24)) {
        auto input = std::make_unique<dflash2_selector_input>(model, g.cparams.ctx_other);
        selector = input.get();
        res->add_input(std::move(input));
    }
    const bool select_sampled = selector && selector->active;
    static const bool condition_wide_pool = [] {
        const char * value = std::getenv("MUSE_38E_POOL");
        return value && std::strcmp(value, "1") == 0;
    }();
    const int64_t wide_values = muse_shortlist::width * (muse_shortlist::width + 1);
    const bool extended = select_sampled && condition_wide_pool && n_embd >= row_used + wide_values + 1;
    const int64_t pool_width = select_sampled ? muse_shortlist::width : top_k;
    const int64_t score_width = extended ? pool_width : top_k;

    static const bool allow_selective_pool = muse38j_pool::enabled();
    ggml_backend_t pool_head_backend = nullptr;
    ggml_backend_t pool_score_backend = nullptr;
    bool pool_scores_host = false;
    dflash2_pool_input * pool_input = nullptr;
    if (allow_selective_pool && n_blocks == 1 && n_tokens == block_size &&
            (n_tokens == 8 || n_tokens == 16) && top_k == muse38j_pool::narrow_width &&
            n_embd > muse38j_pool::marker_offset && res->t_logits->ne[0] >= muse38j_pool::wide_width &&
            res->t_logits->ne[0] <= (1 << 24) &&
            model.dflash_selector_prev->ne[1] == res->t_logits->ne[0] &&
            model.dflash_selector_next->ne[1] == res->t_logits->ne[0] && rank <= 1024) {
        auto input = std::make_unique<dflash2_pool_input>(model, g.cparams.ctx_other);
        if (input->active && !select_sampled) {
            pool_head_backend = dflash2_backend_for_weight(g.sched, llama_model_dflash::get_lm_head(g, model), false);
            pool_score_backend = dflash2_backend_for_weight(g.sched, model.dflash_selector_prev);
            if (pool_score_backend != dflash2_backend_for_weight(g.sched, model.dflash_selector_next)) {
                pool_score_backend = nullptr;
            }
            if (!pool_score_backend && pool_head_backend &&
                    muse38j_pool::dflash2_host_score_weight(model.dflash_selector_prev) &&
                    muse38j_pool::dflash2_host_score_weight(model.dflash_selector_next)) {
                for (int i = 0; i < ggml_backend_sched_get_n_backends(g.sched); ++i) {
                    auto * backend = ggml_backend_sched_get_backend(g.sched, i);
                    if (ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                        pool_score_backend = backend;
                        pool_scores_host = true;
                        break;
                    }
                }
            }
        }
        pool_input = static_cast<dflash2_pool_input *>(res->add_input(std::move(input)));
    }
    const bool selective_pool = pool_head_backend && pool_score_backend;
    const int64_t packed_width = selective_pool ? row_used : n_embd;
    ggml_tensor * candidates = ggml_top_k(ctx0, res->t_logits, pool_width);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * gathered = ggml_get_rows(ctx0, logits_rows, candidates);
    ggml_tensor * unary = ggml_reshape_2d(ctx0, gathered, pool_width, n_tokens);

    // Pin the vocabulary gather beside the shared head. Only the shortlisted IDs and logits cross devices.
    static const bool local_scores = std::getenv("MUSE_LOCAL_SCORES") != nullptr;
    const bool legacy_placement = local_scores && n_tokens == 8 && n_blocks == 1 &&
        top_k == 16 && res->t_logits->ne[0] == 202048 && !model.output && g.cparams.ctx_other;
    if ((legacy_placement || select_sampled) && g.sched) {
        const auto * head = llama_model_dflash::get_lm_head(g, model);
        auto * dev = head && head->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(head->buffer)) : nullptr;
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            ggml_backend_dev_supports_op(dev, candidates) && ggml_backend_dev_supports_op(dev, gathered)) {
            for (int ib = 0; ib < ggml_backend_sched_get_n_backends(g.sched); ++ib) {
                auto * backend = ggml_backend_sched_get_backend(g.sched, ib);
                if (ggml_backend_get_device(backend) != dev) {
                    continue;
                }
                ggml_backend_sched_set_tensor_backend(g.sched, candidates, backend);
                ggml_backend_sched_set_tensor_backend(g.sched, gathered, backend);
                if (!select_sampled) {
                    ggml_build_forward_expand(g.gf, unary);
                    static const bool noted = [dev] {
                        LLAMA_LOG_INFO("Muse local draft scores active on %s\n", ggml_backend_dev_name(dev));
                        return true;
                    }();
                    (void) noted;
                }
                break;
            }
        }
    }

    if (select_sampled) {
        selector->data = ggml_new_tensor_1d(ctx0, GGML_TYPE_I8, sizeof(muse_shortlist::settings));
        ggml_set_input(selector->data);
        ggml_tensor * args[] = {candidates, unary, selector->data};
        ggml_tensor * shortlist = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2 * score_width, n_tokens, 1, 1,
                args, 3, dflash2_sample_candidates, 1, nullptr);
        g.cb(shortlist, "dflash2_sampled_shortlist", -1);
        candidates = ggml_cast(ctx0, ggml_view_2d(ctx0, shortlist, score_width, n_tokens, shortlist->nb[1], 0), GGML_TYPE_I32);
        unary = ggml_cont(ctx0, ggml_view_2d(ctx0, shortlist, score_width, n_tokens, shortlist->nb[1], score_width * sizeof(float)));
        if (extended) {
            static const bool wide_reported = [] {
                LLAMA_LOG_INFO("Muse 38e 64x64 conditioned DFlash2 pool active\n");
                return true;
            }();
            (void) wide_reported;
        }
        static const bool reported = [] {
            LLAMA_LOG_INFO("Muse 38e sampling-aware DFlash2 shortlist active (64 to 16)\n");
            return true;
        }();
        (void) reported;
    }
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, score_width, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      score_width, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, score_width, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, score_width, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, score_width * n_pos * n_blocks)),
                rank, score_width, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, gate_bcast);
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, score_width, score_width, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, score_width, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * ids = ggml_cast(ctx0, cand_run, GGML_TYPE_F32);
        if (!extended) {
            ggml_tensor * row = ggml_concat(ctx0, ids,
                    ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
            return selective_pool ? row : ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
        }

        // Preserve the narrow prefix for consumers that only understand the original lattice.
        ggml_tensor * narrow_ids = ggml_view_3d(ctx0, ids, top_k, n_pos, n_blocks, ids->nb[1], ids->nb[2], 0);
        ggml_tensor * narrow_scores = ggml_cont(ctx0, ggml_view_4d(ctx0, score, top_k, top_k, n_pos, n_blocks,
                    score->nb[1], score->nb[2], score->nb[3], 0));
        ggml_tensor * narrow = ggml_concat(ctx0, narrow_ids,
                ggml_reshape_3d(ctx0, narrow_scores, top_k * top_k, n_pos, n_blocks), 0);
        ggml_tensor * wide = ggml_concat(ctx0, ids,
                ggml_reshape_3d(ctx0, score, score_width * score_width, n_pos, n_blocks), 0);
        ggml_tensor * marker = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_pos, n_blocks), -3864.0f);
        ggml_tensor * row = ggml_concat(ctx0, ggml_concat(ctx0, narrow, wide, 0), marker, 0);
        return ggml_pad(ctx0, row, n_embd - row_used - wide_values - 1, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, packed_width, 1, n_blocks), 0.0f);
    ggml_tensor * anchor_ids = nullptr;

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, score_width, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                score_width * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, packed_width, block_size * n_blocks);
    if (selective_pool) {
        pool_input->expand = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(pool_input->expand);
        ggml_set_name(pool_input->expand, "muse_38j_pool_expand");
        ggml_tensor * top_k_args[] = {res->t_logits, packed, pool_input->expand};
        auto * shortlist = ggml_custom_4d(ctx0, GGML_TYPE_F32, muse38j_pool::shortlist_values, block_size, 1, 1,
                top_k_args, 3, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_muse_38j_pool_top_k"));
        auto * pool_gate = ggml_is_contiguous(gate) ? gate : ggml_cont(ctx0, gate);
        ggml_tensor * score_args[] = {
            packed, shortlist, pool_gate, anchor_ids, model.dflash_selector_prev, model.dflash_selector_next,
        };
        auto * pooled = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, block_size, 1, 1, score_args, 6,
                pool_scores_host ? muse38j_pool::dflash2_pool_scores_host : nullptr, GGML_N_TASKS_MAX,
                pool_scores_host ? nullptr : const_cast<char *>("ggml_internal_muse_38j_pool_scores"));
        if (ggml_backend_supports_op(pool_head_backend, shortlist) &&
                ggml_backend_supports_op(pool_score_backend, pooled)) {
            const float cap = hparams.dflash_softcap_post ? hparams.f_final_logit_softcapping : 0.0f;
            std::memcpy(pooled->op_params + GGML_INTERNAL_OP_PARAMS, &cap, sizeof(cap));
            ggml_backend_sched_set_tensor_backend(g.sched, shortlist, pool_head_backend);
            ggml_backend_sched_set_tensor_backend(g.sched, pooled, pool_score_backend);
            packed = pooled;
            static const bool reported = [] {
                LLAMA_LOG_INFO("Muse 38j selective greedy DFlash2 pool active (16 to 64)\n");
                return true;
            }();
            (void) reported;
        } else {
            packed = ggml_pad(ctx0, packed, n_embd - packed_width, 0, 0, 0);
        }
    }
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        build_inject();
        return;
    }

    const bool is_block = is_draft_block(*this);

    ggml_tensor * inp_tokens  = build_inp_tokens();
    ggml_tensor * inp_out_ids = is_block ? nullptr : build_inp_out_ids();
    ggml_tensor * cur         = build_layers(inp_tokens, inp_out_ids);

    build_logits(cur);

    if (is_block) {
        build_dflash2_selector(*this, model, inp_tokens);
    }
}
