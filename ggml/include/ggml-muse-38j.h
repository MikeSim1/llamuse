#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_backend;
struct ggml_tensor;

enum {
    GGML_MUSE_38J_TREE_ROWS = 16,
    GGML_MUSE_38J_MAX_SHAPES = 4,
    GGML_MUSE_38J_MAX_EOG = 32,
    GGML_MUSE_38J_MAX_RECYCLE = 64,
    GGML_MUSE_38J_RECYCLE_CHOICES = 3,
};

struct ggml_muse_38j_recycle_entry {
    int32_t predecessor;
    int32_t count;
    int32_t token[GGML_MUSE_38J_RECYCLE_CHOICES];
    double prior[GGML_MUSE_38J_RECYCLE_CHOICES];
};

struct ggml_muse_38j_tree_shape {
    int32_t rows;
    int32_t leaf_cap;
    double verifier_us;
    double correction;
};

struct ggml_muse_38j_tree_request {
    const float * host_lattice;
    const void * draft_context;
    // Pointer to muse38j::fork_profile. Copied before dispatch.
    const void * fork_profile;
    const struct ggml_muse_38j_recycle_entry * recycle;
    int32_t recycle_count;
    int32_t row_stride;
    int32_t lattice_rows;
    int32_t rows;
    int32_t anchor;
    int32_t vocabulary;
    int32_t leaf_cap;
    int32_t eog_count;
    int32_t eog[GGML_MUSE_38J_MAX_EOG];
    int32_t second_count;
    int32_t second[GGML_MUSE_38J_TREE_ROWS - 1];
    // Zero requests the single topology in rows and leaf_cap.
    int32_t shape_count;
    struct ggml_muse_38j_tree_shape shape[GGML_MUSE_38J_MAX_SHAPES];
};

struct ggml_muse_38j_tree_result {
    int32_t rows;
    int32_t leaves;
    int32_t deepest;
    int32_t parent[GGML_MUSE_38J_TREE_ROWS];
    int32_t depth[GGML_MUSE_38J_TREE_ROWS];
    int32_t pred[GGML_MUSE_38J_TREE_ROWS];
    int32_t token[GGML_MUSE_38J_TREE_ROWS];
    double score[GGML_MUSE_38J_TREE_ROWS];
    int32_t shape_index;
};

typedef bool (*ggml_muse_38j_tree_build_fn)(const struct ggml_muse_38j_tree_request *,
        struct ggml_muse_38j_tree_result *);
typedef bool (*ggml_muse_38j_lattice_capture_fn)(struct ggml_backend *, const struct ggml_tensor *,
        const void * draft_context);

#ifdef __cplusplus
}
#endif
