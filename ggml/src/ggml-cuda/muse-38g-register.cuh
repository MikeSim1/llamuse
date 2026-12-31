#pragma once

namespace muse_38g_register {

#if defined(CP_ASYNC_AVAILABLE)
static __device__ __forceinline__ int2 transpose_pair(int x, int y, int lane) {
    const bool odd = (lane & 1) != 0;
    const int peer = __shfl_xor_sync(0xffffffffu, odd ? x : y, 1);
    return odd ? make_int2(peer, y) : make_int2(x, peer);
}

// Pair two adjacent K32 fragments. Four lanes each load two aligned words.
// A register exchange gives the MMA lanes [a0,b0] and [a1,b1].
static __device__ __forceinline__ int2 iq4_pair(const int * codes, int lane) {
    const uint2 stored = __ldg(reinterpret_cast<const uint2 *>(codes) + (lane >> 1) + 2*(lane & 1));
    return transpose_pair(int(stored.x), int(stored.y), lane);
}

static __device__ __forceinline__ int2 iq2xs_pair(const uint16_t * codes, int lane) {
    const int offset = (lane >> 1) + 2*(lane & 1);
    // IQ2_XS GGUF blocks alternate their 32-bit alignment. The pointer
    // always meets 16-bit alignment, including at the end of a matrix.
    if (uintptr_t(codes) % alignof(ushort2) == 0) {
        const ushort2 words = __ldg(reinterpret_cast<const ushort2 *>(codes) + offset);
        return transpose_pair(words.x, words.y, lane);
    }
    return make_int2(__ldg(codes + lane), __ldg(codes + 4 + lane));
}
#endif

} // namespace muse_38g_register
