#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_muse_38kn_resident_attention(int device, int rows, const ggml_tensor * dst);
void ggml_cuda_muse_attention_refresh_check();
bool ggml_cuda_muse_38i_has_compact_mask(const ggml_tensor * dst);
bool ggml_cuda_muse_38j_has_tree_mask(const ggml_tensor * dst);
bool ggml_cuda_muse_38j_mask_supported(int device);
bool ggml_cuda_muse_38i_prefill_supported(int device);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

void dense_attention_phase(uint64_t request, int64_t remaining, int64_t generated, int32_t batch);
void dense_attention_verify(int event, int32_t committed_rows);
void dense_attention_physical(int32_t logical_end, int32_t physical_end, int32_t width);
bool dense_attention_refresh(uint64_t request, int64_t generated, bool full, const int32_t * offsets, int count);
void dense_attention_release(const void * start, size_t size);
void muse_lc_invalidate(const void * base, int first, int count, const void * primary_key);
int muse_38g_hidraft_evidence(const void * base, int32_t * rows, int capacity);
void muse_38g_hidraft_set_request(uint64_t request);
void muse_38g_kv_external_write(const ggml_tensor * tensor, size_t offset, size_t size);
void muse_lc_set_terms(const void * base, const int32_t * pages, int count);
void muse_lc_release(const void * start, size_t size);
void muse_lc_borrow_prefix(const void * base, const void * local, size_t rows, size_t pitch);
void muse_lc_return_prefix(const void * base, size_t size);
