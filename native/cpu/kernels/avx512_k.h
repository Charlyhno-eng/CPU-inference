#pragma once
#include "blocks.h"

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Load the Q4_K or Q5_K scales and offsets once per 256 weights. The high two
// bits of the first eight bytes complete the last eight 4-bit values.
static inline __attribute__((always_inline)) void wide45(bool five, const Byte *p,
                                                         const Input inputs[][32], int n, int count,
                                                         float *out, int stride) {
    __m512 sum[4] = {0};
    __m256 bias[4] = {0}, sum5[4] = {0};
    float bias5[4] = {0};
    for (int j = 0; j < n; j += 256, p += five ? 176 : 144) {
        if (count == 1)
            prefetch_weights(p);
        __m128 factors = _mm_cvtph_ps(_mm_loadu_si32(p));
        float d = _mm_cvtss_f32(factors);
        float dmin = _mm_cvtss_f32(_mm_shuffle_ps(factors, factors, 1));
        __m128i raw = _mm_loadu_si128((const __m128i *)(p + 4));
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 2), _mm_set1_epi8(48));
        __m128i packed = _mm_srli_si128(raw, 8);
        __m128i parts = _mm_unpacklo_epi32(packed, _mm_srli_epi16(packed, 4));
        __m128i sc = _mm_unpacklo_epi32(_mm_and_si128(raw, _mm_set1_epi8(63)),
                                        _mm_or_si128(hi, _mm_and_si128(parts, _mm_set1_epi8(15))));
        // Each sum fits in a signed word and each minimum has a zero upper word.
        __m256i mins = _mm256_cvtepu8_epi32(_mm_srli_si128(sc, 8));
        for (int b = 0; b < count; b++) {
            const Input *q = &inputs[b][j / 256];
            __m256i offsets = _mm256_madd_epi16(mins, LOAD(q->sum));
            if (five) {
                // Match the AVX2 kernel's integer reduction before scaling.
                __m128i pair = _mm_add_epi32(_mm256_castsi256_si128(offsets),
                                             _mm256_extracti128_si256(offsets, 1));
                pair = _mm_add_epi32(pair, _mm_srli_si128(pair, 8));
                pair = _mm_add_epi32(pair, _mm_srli_si128(pair, 4));
                // Keep the original rounding order even with -ffast-math.
                float scaled = q->d * _mm_cvtsi128_si32(pair);
                bias5[b] = fmaf(scaled, dmin, bias5[b]);
            } else
                bias[b] = _mm256_fmadd_ps(_mm256_set1_ps(q->d * dmin),
                                          _mm256_cvtepi32_ps(offsets), bias[b]);
        }
        __m512i scales = _mm512_cvtepu8_epi32(sc);
        // Independent integer chains hide VNNI latency in single-token decode.
        __m512i acc[4] = {0}, odd[4] = {0};
        for (int k = 0; k < 2; k++) {
            __m512i u = _mm512_loadu_si512(p + 16 + 32 * five + 64 * k);
            __m512i mask = _mm512_set1_epi8(15);
            for (int r = 0; r < 2; r++) {
                __m512i v = _mm512_and_si512(r ? _mm512_srli_epi16(u, 4) : u, mask);
                if (five) {
                    __m512i high = _mm512_broadcast_i64x4(LOAD(p + 16));
                    int bit = 1 << (4 * k + r);
                    __m512i bits = _mm512_mask_set1_epi8(_mm512_set1_epi8(bit),
                                                         0xffffffff00000000ULL, bit << 2);
                    v = _mm512_mask_add_epi8(v, _mm512_test_epi8_mask(high, bits), v,
                                             _mm512_set1_epi8(16));
                }
                for (int b = 0; b < count; b++) {
                    const Input *q = &inputs[b][j / 256];
                    __m512i x = _mm512_load_si512(q->x + 128 * k + 64 * r);
                    __m512i idx =
                        _mm512_mask_add_epi32(_mm512_set1_epi32(4 * k + r), 0xff00,
                                              _mm512_set1_epi32(4 * k + r), _mm512_set1_epi32(2));
                    __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, x);
                    // Four products fit in int16. The upper scale word is zero.
                    __m512i *lane = count == 1 && (r & 1) ? odd : acc;
                    lane[b] = _mm512_dpwssd_epi32(lane[b], prod, _mm512_permutexvar_epi32(idx, scales));
                }
            }
        }
        if (count == 1) acc[0] = _mm512_add_epi32(acc[0], odd[0]);
        for (int b = 0; b < count; b++) {
            const Input *q = &inputs[b][j / 256];
            if (five) {
                __m256i pair = _mm256_add_epi32(_mm512_castsi512_si256(acc[b]),
                                                _mm512_extracti64x4_epi64(acc[b], 1));
                sum5[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pair), _mm256_set1_ps(q->d * d),
                                          sum5[b]);
            } else
                sum[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b]), _mm512_set1_ps(q->d * d),
                                         sum[b]);
        }
    }
    for (int b = 0; b < count; b++)
        out[b * stride] =
            five ? total(sum5[b]) - bias5[b] : _mm512_reduce_add_ps(sum[b]) - total(bias[b]);
}
static inline __attribute__((always_inline)) void wide6(const Byte *p, const Input inputs[][32],
                                                        int n, int count, float *out, int stride) {
    __m512 sum[4] = {0};
    for (int j = 0; j < n; j += 256, p += 210) {
        if (count == 1)
            prefetch_weights(p);
        if (count == 1)
            __builtin_prefetch((const void *)((uintptr_t)p + 1664), 0, 3);
        __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 192)));
        sc = _mm512_and_si512(sc, _mm512_set1_epi32(65535));
        __m512i high = _mm512_loadu_si512(p + 128);
        // Independent integer chains hide VNNI latency in single-token decode.
        __m512i acc[4] = {0}, odd[4] = {0};
        for (int r = 0; r < 4; r++) {
            __m512i low = _mm512_inserti64x4(_mm512_castsi256_si512(LOAD(p + (r % 2) * 32)),
                                             LOAD(p + 64 + (r % 2) * 32), 1);
            if (r >= 2)
                low = _mm512_srli_epi16(low, 4);
            __m512i u =
                _mm512_or_si512(_mm512_and_si512(low, _mm512_set1_epi8(15)),
                                _mm512_and_si512(_mm512_slli_epi16(high, 4), _mm512_set1_epi8(48)));
            high = _mm512_srli_epi16(high, 2);
            for (int b = 0; b < count; b++) {
                const Input *q = &inputs[b][j / 256];
                __m512i x = _mm512_load_si512(q->x + 64 * r);
                __m512i prod = _mm512_dpbusd_epi32(q->correction[r], u, x);
                __m512i idx = _mm512_add_epi32(
                    _mm512_set1_epi32(2 * r),
                    _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 8, 8, 8, 8, 9, 9, 9, 9));
                __m512i *lane = count == 1 && (r & 1) ? odd : acc;
                lane[b] = _mm512_dpwssd_epi32(lane[b], prod, _mm512_permutexvar_epi32(idx, sc));
            }
        }
        for (int b = 0; b < count; b++) {
            const Input *q = &inputs[b][j / 256];
            if (count == 1) acc[0] = _mm512_add_epi32(acc[0], odd[0]);
            sum[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b]),
                                     _mm512_set1_ps(q->d * half(p + 208)), sum[b]);
        }
    }
    for (int b = 0; b < count; b++)
        out[b * stride] = _mm512_reduce_add_ps(sum[b]);
}
// IQ4_XS has a signed scale per 32 weights. Decode pairs of groups with
// a byte shuffle and preserve the AVX2 kernel's eight-lane reduction.
static inline float wide_iq4(const Byte *p, const Input *q, int n) {
    __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    __m256 sum = _mm256_setzero_ps();
    for (int j = 0; j < n; j += 256, p += 136, q++) {
        prefetch_weights(p);
        __m256i low = _mm256_srlv_epi32(_mm256_broadcastd_epi32(_mm_loadu_si32(p + 4)),
                                        _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
        __m256i high = _mm256_srlv_epi32(_mm256_broadcastd_epi32(_mm_loadu_si16(p + 2)),
                                         _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
        __m256i scales = _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi32(15)),
            _mm256_and_si256(_mm256_slli_epi32(high, 4), _mm256_set1_epi32(48)));
        // A four-term IQ4 dot can exceed int16, so multiply in int32.
        scales = _mm256_sub_epi32(scales, _mm256_set1_epi32(32));
        __m512i acc = _mm512_setzero_si512();
        for (int g = 0; g < 4; g++) {
            __m512i raw = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,1,0,1,2,3,2,3),
                                                   _mm512_zextsi256_si512(LOAD(p + 8 + g * 32)));
            __m512i idx = _mm512_mask_srli_epi16(raw, 0xff00ff00, raw, 4);
            __m512i w = _mm512_shuffle_epi8(table, _mm512_and_si512(idx, _mm512_set1_epi8(15)));
            __m512i x = _mm512_load_si512(q->x + 64 * g);
            x = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(w), _mm512_setzero_si512(), x);
            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(w), x);
            __m512i sel = _mm512_mask_set1_epi32(_mm512_set1_epi32(2 * g), 0xff00, 2 * g + 1);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod,
                _mm512_permutexvar_epi32(sel, _mm512_zextsi256_si512(scales))));
        }
        __m256i pair = _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pair), _mm256_set1_ps(q->d * half(p)), sum);
    }
    return total(sum);
}
#endif
