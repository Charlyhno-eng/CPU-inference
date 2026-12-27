#pragma once
#include "avx512_iq3.h"

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Four consecutive rows, interleaved at 256-weight boundaries. The GGUF
// stays mapped for prompt batches, tails and individual vocabulary rows.
static int tile_bytes(int type) {
    switch (type) {
    case 12: return 148; // expand twelve packed scale/min bytes to sixteen
    case 14: return 210;
    case 18: return 98;
    case 21: return 110;
    default: return 0;
    }
}

static void pack_rows(const Tensor *t, int expert, Byte *dst) {
    int blocks = t->n / 256, size = tile_bytes(t->type);
    const Byte *base = t->p + (size_t)expert * t->m * t->stride;
    for (int r = 0; r < t->m; r += 4)
        for (int j = 0; j < blocks; ++j)
            for (int k = 0; k < 4; ++k, dst += size) {
                const Byte *p = base + (size_t)(r + k) * t->stride + j * (t->stride / blocks);
                if (t->type == 12) {
                    memcpy(dst, p, 4);
                    for (int h = 0; h < 8; h++) {
                        dst[4 + h] = scale(p + 4, h);
                        dst[12 + h] = minimum(p + 4, h);
                    }
                    memcpy(dst + 20, p + 16, 128);
                } else if (t->type == 14) {
                    // Align the two low halves with the activation permutation.
                    memcpy(dst, p, 32);
                    memcpy(dst + 32, p + 64, 32);
                    memcpy(dst + 64, p + 32, 32);
                    memcpy(dst + 96, p + 96, 114);
                } else {
                    memcpy(dst, p, size);
                }
            }
}

static inline __attribute__((always_inline))
void four_rows(const Byte *p, const Input *q, float *out, int blocks, int type) {
    __m512 sum[4] = {0};
    __m256 bias[4] = {0};
    int size = tile_bytes(type);
    for (int j = 0; j < blocks; j++, q++) {
        prefetch_weights(p);
        __m512i x[4];
        if (type == 12 || type == 14)
            for (int h = 0; h < 4; h++)
                x[h] = _mm512_load_si512(q->x + 64 * h);
        for (int lane = 0; lane < 4; lane++, p += size) {
            __m512i acc = _mm512_setzero_si512();
            if (type == 12) {
                __m256i mins = _mm256_cvtepu8_epi32(_mm_loadu_si64(p + 12));
                __m256i correction = _mm256_madd_epi16(mins, LOAD(q->sum));
                bias[lane] = _mm256_fmadd_ps(_mm256_set1_ps(q->d * half(p + 2)),
                                           _mm256_cvtepi32_ps(correction), bias[lane]);
                __m512i scales = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p + 4)));
                for (int h = 0; h < 4; h++) {
                    __m512i v = _mm512_loadu_si512(p + 20 + 64 * (h / 2));
                    if (h & 1) v = _mm512_srli_epi16(v, 4);
                    v = _mm512_and_si512(v, _mm512_set1_epi8(15));
                    int a = 4 * (h / 2) + (h & 1);
                    __m512i idx = _mm512_mask_set1_epi32(_mm512_set1_epi32(a), 0xff00, a + 2);
                    __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, x[h]);
                    acc = _mm512_dpwssd_epi32(acc, prod, _mm512_permutexvar_epi32(idx, scales));
                }
            } else if (type == 14) {
                __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 192)));
                sc = _mm512_and_si512(sc, _mm512_set1_epi32(65535));
                __m512i high = _mm512_loadu_si512(p + 128);
                for (int h = 0; h < 4; h++) {
                    __m512i low = _mm512_loadu_si512(p + 64 * (h & 1));
                    if (h >= 2) low = _mm512_srli_epi16(low, 4);
                    __m512i v = _mm512_or_si512(_mm512_and_si512(low, _mm512_set1_epi8(15)),
                        _mm512_and_si512(_mm512_slli_epi16(high, 4), _mm512_set1_epi8(48)));
                    high = _mm512_srli_epi16(high, 2);
                    __m512i prod = _mm512_dpbusd_epi32(q->correction[h], v, x[h]);
                    __m512i idx = _mm512_add_epi32(_mm512_set1_epi32(2 * h),
                        _mm512_setr_epi32(0,0,0,0,1,1,1,1,8,8,8,8,9,9,9,9));
                    acc = _mm512_dpwssd_epi32(acc, prod, _mm512_permutexvar_epi32(idx, sc));
                }
            } else {
                sum[lane] = iq3_block(p, q, type, sum[lane]);
                continue;
            }
            float d = half(p + (type == 14 ? 208 : 0));
            sum[lane] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(q->d * d), sum[lane]);
        }
    }
    for (int k = 0; k < 4; k++)
        out[k] = _mm512_reduce_add_ps(sum[k]) - (type == 12 ? total(bias[k]) : 0.f);
}

// Preserve each Q8_0 row's eight-lane reduction and FMA order while
// processing two rows at once with a shared activation load.
static inline void two_q8(const Byte *p, int stride, const Input *q, int n, float *out) {
    __m512 sum = _mm512_setzero_ps();
    for (int j = 0; j < n; j += 256, q++)
        for (int g = 0; g < 8; g++, p += 34) {
            __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(LOAD(p + 2)),
                                           LOAD(p + stride + 2), 1);
            __m512i x = _mm512_broadcast_i64x4(LOAD(q->x + g * 32));
            x = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(w), _mm512_setzero_si512(), x);
            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(w), x);
            __m512 d = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(q->d * half(p)),
                                            _mm512_set1_ps(q->d * half(p + stride)));
            sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), d, sum);
        }
    out[0] = total(_mm512_castps512_ps256(sum));
    out[1] = total(_mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(sum), 1)));
}
#endif
