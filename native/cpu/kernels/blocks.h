#pragma once
#include <immintrin.h>
#include "quant.h"
#include "grids.h"

static inline float half(const Byte *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}
static inline int scale(const Byte *s, int j) {
    return j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
}
static inline int minimum(const Byte *s, int j) {
    return j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
}

typedef struct {
    _Alignas(64) int8_t x[256];
    float d;
    union {
        int sum[8];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i correction[4];
#endif
    };
} Input;

#define LOAD(x) _mm256_loadu_si256((const __m256i *)(x))
static inline float total(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_hadd_ps(s, s));
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// During decode the next row follows immediately in the mapped tensor.
// Issue non-faulting hints ahead of the stream, including across page
// boundaries. Use integer addresses since the last hint can pass the end.
static inline void prefetch_weights(const Byte *p) {
    __builtin_prefetch((const void *)((uintptr_t)p + 1536), 0, 3);
    __builtin_prefetch((const void *)((uintptr_t)p + 1600), 0, 3);
}
#endif
