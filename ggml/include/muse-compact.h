#pragma once
#include <cstdint>
#include "ggml-backend.h"

// Shared wire layout. A result is a superset, never an approximate top-k.
namespace muse_compact {
constexpr int n_rows=8, n_vocab=202048, buckets=64, capacity=1024;
struct item { int32_t id; float logit; };
struct row { int32_t count; item data[capacity]; };
struct state {
    void * scratch=nullptr;
    const row * host=nullptr;
    void (*restore)(state &, float *, int)=nullptr;
    void (*destroy)(state &)=nullptr;
    bool live=false;
    bool shadow=false;
    bool failed=false;
    int raw=0;
};
using submit_fn=bool (*)(state &,ggml_backend_t,const ggml_tensor *);
}
