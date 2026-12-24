#pragma once
#include "blocks.h"

static inline __m256i dp(__m256i a, __m256i b) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1));
#endif
}
static inline __attribute__((always_inline)) float fast(const Byte *p, int type, const Input *q,
                                                        int n) {
    __m256 result = _mm256_setzero_ps();
    float bias = 0;
    for (int j = 0; j < n; j += 256, q++) {
        __m256i acc = _mm256_setzero_si256();
        int sub = 0;
        if (type == 14) {
            for (int h = 0; h < 2; h++) {
                __m256i high = LOAD(p + 128 + 32 * h);
                for (int r = 0; r < 4; r++) {
                    int g = 4 * h + r;
                    __m256i low = LOAD(p + 64 * h + 32 * (r % 2));
                    if (r >= 2)
                        low = _mm256_srli_epi16(low, 4);
                    __m256i u = _mm256_or_si256(
                        _mm256_and_si256(low, _mm256_set1_epi8(15)),
                        _mm256_and_si256(_mm256_slli_epi16(high, 4), _mm256_set1_epi8(48)));
                    high = _mm256_srli_epi16(high, 2);
                    __m256i x = LOAD(q->x + g * 32);
                    __m256i prod = _mm256_sub_epi32(dp(u, x), dp(_mm256_set1_epi8(32), x));
                    int a = (int8_t)p[192 + g * 2], b = (int8_t)p[193 + g * 2];
                    acc = _mm256_add_epi32(
                        acc, _mm256_mullo_epi32(prod, _mm256_setr_epi32(a, a, a, a, b, b, b, b)));
                }
            }
            result = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(q->d * half(p + 208)),
                                     result);
            p += 210;
        } else if (type == 18 || type == 21 || type == 23) {
            for (int g = 0; g < 8; g++) {
                __m256i x = LOAD(q->x + g * 32), prod;
                int sc;
                if (type == 23) {
                    sc = (((p[4 + g / 2] >> (4 * (g % 2))) & 15) |
                          (((p[2 + g / 4] >> (2 * (g % 4))) & 3) << 4)) -
                         32;
                    __m128i a = _mm_loadu_si128((const __m128i *)(p + 8 + g * 16));
                    __m256i idx = _mm256_set_m128i(_mm_srli_epi16(a, 4), a);
                    __m256i w = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(
                                                        (const __m128i *)kvalues_iq4nl)),
                                                    _mm256_and_si256(idx, _mm256_set1_epi8(15)));
                    prod = dp(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
                } else {
                    uint32_t bits;
                    memcpy(&bits, p + 66 + 4 * g, 4);
                    __m256i idx =
                        _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(p + 2 + 8 * g)));
                    uint32_t signs;
                    if (type == 18) {
                        sc = 1 + 2 * (bits >> 28);
                        signs = (unsigned)ksigns_iq2xs[bits & 127] |
                                ((unsigned)ksigns_iq2xs[(bits >> 7) & 127] << 8) |
                                ((unsigned)ksigns_iq2xs[(bits >> 14) & 127] << 16) |
                                ((unsigned)ksigns_iq2xs[(bits >> 21) & 127] << 24);
                    } else {
                        sc = 1 + 2 * ((p[106 + g / 2] >> (4 * (g % 2))) & 15);
                        idx = _mm256_or_si256(
                            idx, _mm256_and_si256(
                                     _mm256_sllv_epi32(_mm256_set1_epi32(p[66 + g]),
                                                       _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                                     _mm256_set1_epi32(256)));
                        memcpy(&signs, p + 74 + 4 * g, 4);
                    }
                    __m256i w = _mm256_i32gather_epi32(
                        (const int *)(type == 18 ? iq3xxs_grid : iq3s_grid), idx, 4);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                    x = _mm256_mask_sub_epi8(x, signs, _mm256_setzero_si256(), x);
#else
                    __m256i mask = _mm256_shuffle_epi8(_mm256_set1_epi32(signs),
                                                       _mm256_setr_epi64x(0, 0x0101010101010101LL,
                                                                          0x0202020202020202LL,
                                                                          0x0303030303030303LL));
                    mask = _mm256_cmpeq_epi8(
                        _mm256_and_si256(mask, _mm256_set1_epi64x(0x8040201008040201ULL)),
                        _mm256_setzero_si256());
                    x = _mm256_blendv_epi8(_mm256_sub_epi8(_mm256_setzero_si256(), x), x, mask);
#endif
                    prod = dp(w, x);
                }
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(prod, _mm256_set1_epi32(sc)));
            }
            result =
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc),
                                _mm256_set1_ps(q->d * half(p) * (type == 18 ? .25f : 1.f)), result);
            p += type == 18 ? 98 : type == 21 ? 110 : 136;
        } else if (type == 8) {
            for (int g = 0; g < 8; g++, p += 34) {
                __m256i u = LOAD(p + 2), x = LOAD(q->x + 32 * g);
                __m256i prod = dp(_mm256_abs_epi8(u), _mm256_sign_epi8(x, u));
                result = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(q->d * half(p)),
                                         result);
            }
        } else {
            for (int g = 0; g < 8; g++) {
                __m256i u = LOAD(p + 16 + 32 * (type == 13) + 32 * (g / 2));
                if (g % 2)
                    u = _mm256_srli_epi16(u, 4);
                u = _mm256_and_si256(u, _mm256_set1_epi8(15));
                if (type == 13) {
                    __m256i hi = _mm256_and_si256(LOAD(p + 16), _mm256_set1_epi8(1 << g));
                    u = _mm256_or_si256(
                        u, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_setzero_si256()),
                                               _mm256_set1_epi8(16)));
                }
                __m256i prod = dp(u, LOAD(q->x + 32 * g));
                acc = _mm256_add_epi32(
                    acc, _mm256_mullo_epi32(prod, _mm256_set1_epi32(scale(p + 4, g))));
                sub += minimum(p + 4, g) * q->sum[g];
            }
            bias += q->d * half(p + 2) * sub;
            result =
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(q->d * half(p)), result);
            p += type == 13 ? 176 : 144;
        }
    }
    return total(result) - bias;
}
