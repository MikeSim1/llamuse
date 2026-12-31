#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>

namespace muse_hybrid_cpu {

constexpr int head_size = 128;
constexpr int heads = 32;
constexpr int groups = 2;
constexpr int parts = 3;
constexpr int workers = groups*parts;

struct partial {
    float m;
    float s;
    float v[head_size];
};

static bool available() {
    static const bool supported = [] {
        int ids[4];
        __cpuid(ids, 0);
        if (ids[0] < 7) {
            return false;
        }
        __cpuid(ids, 1);
        const int flags = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29); // FMA, OSXSAVE, AVX, F16C.
        if ((ids[2] & flags) != flags || (_xgetbv(0) & 6) != 6) {
            return false;
        }
        __cpuidex(ids, 7, 0);
        return (ids[1] & (1 << 5)) != 0;
    }();
    return supported;
}

static float half_to_float(uint16_t u) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u)));
}

static __m256 round_half(__m256 v) {
    return _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

template<int bytes>
static void unpack(const char * data, float * out) {
    constexpr int n_quant_blocks = head_size/32;
    for (int b = 0; b < n_quant_blocks; ++b) {
        uint16_t scale;
        std::memcpy(&scale, data, sizeof(scale));
        data += sizeof(scale);
        const auto d = _mm256_set1_ps(half_to_float(scale));
        for (int i = 0; i < bytes; i += 8) {
            int64_t word;
            std::memcpy(&word, data+i, sizeof(word));
            const __m128i packed = _mm_cvtsi64_si128(word);
            if constexpr (bytes == 16) {
                const auto mask = _mm_set1_epi8(15);
                const auto low = _mm256_cvtepu8_epi32(_mm_and_si128(packed, mask));
                const auto high = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(packed, 4), mask));
                const auto eight = _mm256_set1_epi32(8);
                _mm256_store_ps(out+32*b+i, round_half(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(low, eight)))));
                _mm256_store_ps(out+32*b+i+16, round_half(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(high, eight)))));
            } else {
                const auto values = _mm256_cvtepi8_epi32(packed);
                _mm256_store_ps(out+32*b+i, round_half(_mm256_mul_ps(d, _mm256_cvtepi32_ps(values))));
            }
        }
        data += bytes;
    }
}

static float dot(const float * k, const float * q) {
    __m256 even = _mm256_setzero_ps();
    __m256 odd = _mm256_setzero_ps();
    for (int i = 0; i < head_size; i += 16) {
        even = _mm256_fmadd_ps(_mm256_load_ps(k+i), _mm256_load_ps(q+i), even);
        odd = _mm256_fmadd_ps(_mm256_load_ps(k+i+8), _mm256_load_ps(q+i+8), odd);
    }
    const auto both = _mm256_add_ps(even, odd);
    auto h = _mm_add_ps(_mm256_castps256_ps128(both), _mm256_extractf128_ps(both, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(h);
}

static void accumulate(partial & p, const float * value, float score) {
    if (!std::isfinite(score)) {
        return;
    }
    const float nm = p.s > 0.0f ? std::max(score, p.m) : score;
    const float a = p.s > 0.0f && p.m-nm >= -20.0f ? std::exp(p.m-nm) : 0.0f;
    const float b = score-nm >= -20.0f ? std::exp(score-nm) : 0.0f;
    const auto aa = _mm256_set1_ps(a);
    const auto bb = _mm256_set1_ps(b);
    for (int i = 0; i < head_size; i += 8) {
        _mm256_storeu_ps(p.v+i, _mm256_fmadd_ps(bb, _mm256_load_ps(value+i), _mm256_mul_ps(aa, _mm256_loadu_ps(p.v+i))));
    }
    p.m = nm;
    p.s = a*p.s + b;
}

struct input {
    const char * k;
    const char * v;
    const char * q;
    const uint16_t * mask;
    size_t k_stride;
    size_t v_stride;
    size_t k_group;
    size_t v_group;
    size_t q_row;
    size_t q_head;
    int n_rows;
    int n_queries;
    int quant_size;
    float scale;
    partial * out;
};

template<int bytes>
static void calculate(const input & in, int worker) {
    constexpr int heads_per_group = heads/groups;
    const int group = worker/parts;
    const int part = worker%parts;
    const int lo = in.n_rows*part/parts;
    const int hi = in.n_rows*(part+1)/parts;
    partial * const out = in.out + size_t(part)*in.n_queries*heads;
    const char * k_src = in.k + group*in.k_group;
    const char * v_src = in.v + group*in.v_group;
    const auto ds = round_half(_mm256_set1_ps(in.scale));

    // Four queries fit comfortably in L2 with their output accumulators.
    for (int first = 0; first < in.n_queries; first += 4) {
        const int n = std::min(4, in.n_queries-first);
        alignas(32) float queries[4][heads_per_group][head_size];
        for (int t = 0; t < n; ++t) {
            for (int h = 0; h < heads_per_group; ++h) {
                const int head = group*heads_per_group+h;
                const char * raw = in.q + (first+t)*in.q_row + head*in.q_head;
                const auto * q = reinterpret_cast<const float *>(raw);
                for (int d = 0; d < head_size; d += 8) {
                    const auto x = round_half(_mm256_loadu_ps(q+d));
                    _mm256_store_ps(queries[t][h]+d, round_half(_mm256_mul_ps(ds, x)));
                }
                out[(first+t)*heads+head] = {};
            }
        }

        alignas(32) float key[head_size];
        alignas(32) float val[head_size];
        for (int row = lo; row < hi; ++row) {
            float bias[4];
            unsigned visible = 0;
            for (int t = 0; t < n; ++t) {
                const auto half = in.mask[(first+t)*size_t(in.n_rows)+row];
                if (half != 0xfc00u) {
                    visible |= 1u << t;
                    bias[t] = half_to_float(half);
                }
            }
            if (visible == 0) {
                continue;
            }
            unpack<bytes>(k_src+row*in.k_stride, key);
            unpack<bytes>(v_src+row*in.v_stride, val);
            for (int t = 0; t < n; ++t) {
                if ((visible & (1u << t)) == 0) {
                    continue;
                }
                const int head0 = group*heads_per_group;
                auto * p = out+(first+t)*heads+head0;
                for (int h = 0; h < heads_per_group; ++h) {
                    accumulate(p[h], val, dot(key, queries[t][h])+bias[t]);
                }
            }
        }
    }
}

static void run(const input & in) {
    const auto work = [&](int worker) {
        if (in.quant_size == 16) {
            calculate<16>(in, worker);
        } else {
            calculate<32>(in, worker);
        }
    };
    // MSVC runs these tasks on its thread pool. Finish every task before
    // returning so no workers or joins survive CUDA DLL unload.
    std::array<std::future<void>, workers-1> tasks;
    for (int i = 1; i < workers; ++i) {
        try {
            tasks[i-1] = std::async(std::launch::async, work, i);
        } catch (const std::system_error &) {
            work(i);
        }
    }
    work(0);
    for (auto & task : tasks) {
        if (task.valid()) {
            task.get();
        }
    }
}

} // namespace muse_hybrid_cpu
#endif
