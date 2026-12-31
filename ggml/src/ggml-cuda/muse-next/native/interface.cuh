#pragma once
#include <cstddef>
struct ggml_tensor;
struct ggml_backend_cuda_context;
namespace muse_native {
std::size_t allocation_bytes(const ggml_tensor *,int);
bool mark(ggml_tensor *,int);
bool live(const ggml_tensor *);
bool upload(const ggml_tensor *,const void *,std::size_t,std::size_t);
bool download(const ggml_tensor *,void *,std::size_t,std::size_t);
void run(ggml_backend_cuda_context &,const ggml_tensor *,const ggml_tensor *,ggml_tensor *);
}
