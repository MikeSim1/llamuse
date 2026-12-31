#pragma once

#include "head.cuh"

bool muse38kn_head_project_few(ggml_backend_cuda_context & ctx, const ggml_tensor * mat,
        ggml_tensor * out, muse_verify::head_transform transform, muse_verify::winner * tiles);

bool muse38kn_head_project_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * mat,
        ggml_tensor * out, muse_verify::head_transform transform, muse_verify::winner * tiles);
