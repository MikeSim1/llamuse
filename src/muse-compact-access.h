#pragma once
#include "llama.h"
#include "muse-compact.h"

// Internal paired-build API, only present in the private Muse development build.
LLAMA_API const muse_compact::row * llama_muse_candidates(llama_context *,int,bool *);
