#pragma once
// The development checkout shares the kernel sources with the validators.
// A staged full source copy carries the same files beside this header.
#if __has_include("muse-next/graph/dispatch.cuh")
#include "muse-next/graph/dispatch.cuh"
#include "muse-next/verify/backend.cuh"
#else
#include "../../../../../../iq2-next/graph/dispatch.cuh"
#include "../../../../../../iq2-next/verify/backend.cuh"
#endif
