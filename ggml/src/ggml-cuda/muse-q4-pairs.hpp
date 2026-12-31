#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
namespace muse_q4_pairs {
inline bool enabled() {
    static const bool cfg=[] {
        const char * s=std::getenv("MUSE_Q4_PAIRS");
        return s && std::strcmp(s,"1")==0;
    }();
    return cfg;
}
inline uint32_t expand(uint32_t w) {
    w=(w | (w<<8))&0x00ff00ffu;
    return (w | (w<<4))&0x0f0f0f0fu;
}
inline uint32_t zipped(uint32_t lo_hi) {
    return expand(lo_hi&0xffffu) | (expand(lo_hi>>16)<<4);
}
// Uniform-scale Q4_K only, after the loader's ordinary scale checks. Interleave
// paired 4-element vectors to replace byte permutations with a mask and shift.
inline void transform(uint8_t * p, size_t bytes) {
    if (!p || !bytes || bytes%2144) throw std::invalid_argument("Bad Q4_K tile size");
    for(size_t it=0;it<bytes;it+=2144) {
        for(int j=96;j<2144;j+=4) {
            uint32_t word;
            std::memcpy(&word,p+it+j,4);
            word=zipped(word);
            std::memcpy(p+it+j,&word,4);
        }
    }
}
}
