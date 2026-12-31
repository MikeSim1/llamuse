#pragma once

// Exactly one on-disk Q4_0 (16 bytes) or Q8_0 (32 bytes) payload plus d.
// The scale may be only two-byte aligned, so all reads use 16-bit words.
template<int bytes>
struct muse_kv_block {
    half d;
    uint16_t words[bytes/2];
};
static_assert(sizeof(muse_kv_block<16>) == 18 && sizeof(muse_kv_block<32>) == 34);

// Return eight logical elements. Q4_0 stores the second half of the block
// in the high nibbles. Q8_0 stores signed bytes in natural order.
template<int bytes>
static __device__ __forceinline__ uint4 muse_kv_expand8(const muse_kv_block<bytes> & b, int part) {
    static_assert(bytes == 16 || bytes == 32);
    const int first = (part & (bytes/8 - 1))*4;
    const half2 scale = __half2half2(b.d);
    const half2 offset = __float2half2_rn(bytes == 16 ? 1032.f : 1152.f);
    alignas(16) half2 out[4];
#pragma unroll
    for (int j=0; j<4; ++j) {
        uint32_t word = b.words[first+j];
        if constexpr (bytes == 16) {
            word = (word >> ((part & 2)*2)) & 0x0f0f;
        } else {
            word ^= 0x8080;
        }
        // Half 0x6400 + n encodes 1024 + n exactly for each byte.
        const uint32_t packed = __byte_perm(word, 0x64646464u, 0x4140);
        const half2 pair = *reinterpret_cast<const half2 *>(&packed);
        out[j] = __hmul2(scale, __hsub2(pair, offset));
    }
    return *reinterpret_cast<const uint4 *>(out);
}
