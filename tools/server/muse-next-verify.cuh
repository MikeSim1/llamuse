#pragma once
#include <cstdio>
struct common_sampler;
#if __has_include("../../ggml/src/ggml-cuda/muse-next/verify/server.h")
#include "../../ggml/src/ggml-cuda/muse-next/verify/server.h"
#else
#include "../../../../../iq2-next/verify/server.h"
#endif
