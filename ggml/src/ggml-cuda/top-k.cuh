#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_muse38j_pool_top_k_supported(const ggml_tensor * op);
void ggml_cuda_muse38j_pool_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * op);
