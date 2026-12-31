#pragma once
#define MUSE_GRAPH_NATIVE_INTERFACE 1
#if __has_include("muse-next/native/interface.cuh")
#include "muse-next/native/interface.cuh"
#else
#include "../../../../../../iq2-next/native/interface.cuh"
#endif
// Early declarations for the backend's allocation and upload methods.
void muse_next_prepare_tensor_core(const ggml_tensor *);
bool muse_next_canonical_iq2(const ggml_tensor *, int);
bool muse_next_has_native_plan();
