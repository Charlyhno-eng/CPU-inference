#pragma once
#include "blocks.h"

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#if defined(__AVX512VBMI__)
// Transpose the codebooks so one byte permutation decodes one component
// of 64 codewords. Each pair of registers covers 128 possible indices.
static _Alignas(64) Byte columns[3][4][256];
static void __attribute__((constructor)) init_columns(void) {
    for (int page = 0; page < 3; page++)
        for (int j = 0; j < 256; j++) {
            uint32_t word = page ? iq3s_grid[256 * (page - 1) + j] : iq3xxs_grid[j];
            for (int c = 0; c < 4; c++)
                columns[page][c][j] = word >> (8 * c);
        }
}
static inline __m512i lookup(__m512i idx, const Byte *table) {
    __m512i lo =
        _mm512_permutex2var_epi8(_mm512_load_si512(table), idx, _mm512_load_si512(table + 64));
    __m512i hi = _mm512_permutex2var_epi8(_mm512_load_si512(table + 128), idx,
                                          _mm512_load_si512(table + 192));
    return _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
}
static inline void decode_grid(const Byte *p, int type, __m512i weights[4]) {
    // Unpack operates within 128-bit lanes. Interleave groups first so
    // each result lines up with a contiguous 64-byte activation vector.
    __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    __m512i idx = _mm512_permutexvar_epi32(order, _mm512_loadu_si512(p + 2));
    __mmask64 high = 0;
    if (type == 21) {
        uint64_t bits;
        memcpy(&bits, p + 66, 8);
        high = _mm512_movepi8_mask(_mm512_permutexvar_epi32(order, _mm512_movm_epi8(bits)));
    }
    __m512i v[4];
    for (int c = 0; c < 4; c++)
        v[c] = type == 18 ? lookup(idx, columns[0][c])
                          : _mm512_mask_blend_epi8(high, lookup(idx, columns[1][c]),
                                                   lookup(idx, columns[2][c]));
    __m512i a = _mm512_unpacklo_epi8(v[0], v[1]), b = _mm512_unpacklo_epi8(v[2], v[3]);
    __m512i d = _mm512_unpackhi_epi8(v[0], v[1]), e = _mm512_unpackhi_epi8(v[2], v[3]);
    weights[0] = _mm512_unpacklo_epi16(a, b);
    weights[1] = _mm512_unpackhi_epi16(a, b);
    weights[2] = _mm512_unpacklo_epi16(d, e);
    weights[3] = _mm512_unpackhi_epi16(d, e);
}
#endif
// IQ3 stores eight four-weight codewords per group. Decode two groups at
// once and use their packed sign bits directly as the byte-negation mask.
static inline uint32_t expand_signs(uint32_t bits) {
    return (uint32_t)ksigns_iq2xs[bits & 127] | (uint32_t)ksigns_iq2xs[(bits >> 7) & 127] << 8 |
           (uint32_t)ksigns_iq2xs[(bits >> 14) & 127] << 16 |
           (uint32_t)ksigns_iq2xs[(bits >> 21) & 127] << 24;
}
static inline float wide_iq3(const Byte *p, const Input *q, int n, int type) {
    __m512 sum = _mm512_setzero_ps();
    for (int j = 0; j < n; j += 256, q++, p += type == 18 ? 98 : 110) {
        prefetch_weights(p);
        __m512i acc = _mm512_setzero_si512();
        // Eight odd scales, one per 32 weights.
        __m256i levels;
        if (type == 18)
            levels = _mm256_srli_epi32(LOAD(p + 66), 28);
        else {
            __m256i packed = _mm256_broadcastd_epi32(_mm_loadu_si32(p + 106));
            levels = _mm256_and_si256(
                _mm256_srlv_epi32(packed, _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                _mm256_set1_epi32(15));
        }
        __m512i factors = _mm512_zextsi256_si512(
            _mm256_add_epi32(_mm256_slli_epi32(levels, 1), _mm256_set1_epi32(1)));
#if defined(__AVX512VBMI__) && defined(__AVX512BITALG__)
        // Four 7-bit codes per word, each completed with an even parity bit.
        __m256i masks = _mm256_setzero_si256();
        if (type == 18) {
            __m512i codes = _mm512_zextsi256_si512(LOAD(p + 66));
            __m512i shifts = _mm512_set1_epi64(0x352e2720150e0700LL);
            __m512i bits = _mm512_and_si512(_mm512_multishift_epi64_epi8(shifts, codes),
                                            _mm512_set1_epi8(127));
            masks = _mm512_castsi512_si256(_mm512_or_si512(
                bits, _mm512_and_si512(_mm512_slli_epi16(_mm512_popcnt_epi8(bits), 7),
                                       _mm512_set1_epi8(-128))));
        }
#endif
#ifdef __AVX512VBMI__
        __m512i weights[4];
        decode_grid(p, type, weights);
#endif
        for (int g = 0; g < 4; g++) {
            uint64_t signs;
            if (type == 18) {
#if defined(__AVX512VBMI__) && defined(__AVX512BITALG__)
                memcpy(&signs, (const Byte *)&masks + 8 * g, 8);
#else
                uint32_t a, b;
                memcpy(&a, p + 66 + g * 8, 4);
                memcpy(&b, p + 70 + g * 8, 4);
                signs = expand_signs(a) | ((uint64_t)expand_signs(b) << 32);
#endif
            } else
                memcpy(&signs, p + 74 + g * 8, 8);
#ifdef __AVX512VBMI__
            __m512i w = weights[g];
#else
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p + 2 + 16 * g)));
            if (type == 21) {
                uint16_t high;
                memcpy(&high, p + 66 + 2 * g, 2);
                idx = _mm512_mask_add_epi32(idx, high, idx, _mm512_set1_epi32(256));
            }
            __m512i w = _mm512_i32gather_epi32(idx, type == 18 ? iq3xxs_grid : iq3s_grid, 4);
#endif
            __m512i x = _mm512_loadu_si512(q->x + 64 * g);
            x = _mm512_mask_sub_epi8(x, signs, _mm512_setzero_si512(), x);
            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x);
            __m512i index = _mm512_mask_set1_epi32(_mm512_set1_epi32(2 * g), 0xff00, 2 * g + 1);
            __m512i scales = _mm512_permutexvar_epi32(index, factors);
            acc = _mm512_dpwssd_epi32(acc, prod, scales);
        }
        sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc),
                              _mm512_set1_ps(q->d * half(p) * (type == 18 ? .25f : 1.f)), sum);
    }
    return _mm512_reduce_add_ps(sum);
}
#endif
