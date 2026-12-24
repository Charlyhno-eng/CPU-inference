#include "cpu.h"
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
// Row expansion is also the reference path for infrequently used formats.
void unpack(Tensor *t, int row, float *out) {
    const Byte *p = t->p + (size_t)t->stride * row;
    int type = t->type;
    if (type == 0) {
        memcpy(out, p, t->stride);
        return;
    }
    if (type == 30) {
        for (int j = 0; j < t->n; j++) {
            uint32_t u = (uint32_t)p[2 * j] << 16 | (uint32_t)p[2 * j + 1] << 24;
            memcpy(out + j, &u, 4);
        }
        return;
    }
    for (int j = 0; j < t->n; j += 32, out += 32) {
        int g = (j / 32) % 8;
        if (type == 8 || type == 20) {
            float d = half(p);
            for (int k = 0; k < 32; k++)
                out[k] = d * (type == 8 ? (int8_t)p[k + 2]
                                        : kvalues_iq4nl[(p[2 + k % 16] >> (4 * (k / 16))) & 15]);
            p += type == 8 ? 34 : 18;
            continue;
        }
        if (type == 14) {
            int h = g / 4 * 64, r = g % 4;
            for (int k = 0; k < 32; k++) {
                int q = ((p[h + (r % 2) * 32 + k] >> (4 * (r / 2))) & 15) |
                        (((p[128 + h / 2 + k] >> (2 * r)) & 3) << 4);
                out[k] = half(p + 208) * (int8_t)p[192 + 2 * g + k / 16] * (q - 32);
            }
        } else if (type == 12 || type == 13) {
            float a = half(p) * scale(p + 4, g), b = half(p + 2) * minimum(p + 4, g);
            const Byte *q = p + 16 + 32 * (type == 13) + 32 * (g / 2);
            for (int k = 0; k < 32; k++)
                out[k] = a * (((q[k] >> (4 * (g % 2))) & 15) +
                              (type == 13 ? ((p[16 + k] >> g) & 1) * 16 : 0)) -
                         b;
        } else if (type == 23) {
            int sc = ((p[4 + g / 2] >> (4 * (g % 2))) & 15) |
                     (((p[2 + g / 4] >> (2 * (g % 4))) & 3) << 4);
            for (int k = 0; k < 32; k++)
                out[k] = half(p) * (sc - 32) *
                         kvalues_iq4nl[(p[8 + g * 16 + k % 16] >> (4 * (k / 16))) & 15];
        } else if (type == 18 || type == 21) {
            uint32_t bits;
            memcpy(&bits, p + 66 + 4 * g, 4);
            float d = half(p) * (type == 18 ? (.5f + (bits >> 28)) * .5f
                                            : 1 + 2 * ((p[106 + g / 2] >> (4 * (g % 2))) & 15));
            for (int k = 0; k < 8; k++) {
                int s = type == 18 ? ksigns_iq2xs[(bits >> (7 * (k / 2))) & 127]
                                   : p[74 + 4 * g + k / 2];
                int idx = p[2 + 8 * g + k];
                uint32_t grid =
                    type == 18 ? iq3xxs_grid[idx] : iq3s_grid[idx + 256 * ((p[66 + g] >> k) & 1)];
                for (int a = 0; a < 4; a++)
                    out[4 * k + a] =
                        d * ((grid >> (8 * a)) & 255) * (s & (1 << (a + 4 * (k % 2))) ? -1.f : 1.f);
            }
        }
        if (g == 7)
            p += t->stride / (t->n / 256);
    }
}
typedef struct {
    int8_t x[256];
    float d;
    int sum[8];
} Input;
static void quantize(Input *q, const float *x, int n) {
    for (int j = 0; j < n; j += 256, q++, x += 256) {
        float a = 0;
#pragma omp simd reduction(max : a)
        for (int k = 0; k < 256; k++)
            a = fmaxf(a, fabsf(x[k]));
        q->d = a / 127.f;
        float inv = a ? 127.f / a : 0;
        for (int g = 0; g < 8; g++) {
            int s = 0;
#pragma omp simd reduction(+ : s)
            for (int k = 32 * g; k < 32 * g + 32; k++) {
                int u = (int)nearbyintf(x[k] * inv);
                q->x[k] = u;
                s += u;
            }
            q->sum[g] = s;
        }
    }
}
#define LOAD(x) _mm256_loadu_si256((const __m256i *)(x))
static inline __m256i dp(__m256i a, __m256i b) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1));
#endif
}
static inline float total(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_hadd_ps(s, s));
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
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Load the Q4_K scales and offsets once per 256 weights. The high two
// bits of the first eight bytes complete the last eight 4-bit values.
static inline float wide4(const Byte *p, const Input *q, int n) {
    __m512 sum = _mm512_setzero_ps();
    __m256 bias = _mm256_setzero_ps();
    for (int j = 0; j < n; j += 256, p += 144, q++) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(p + 4));
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 2), _mm_set1_epi8(48));
        __m128i packed = _mm_srli_si128(raw, 8);
        __m128i parts = _mm_unpacklo_epi32(packed, _mm_srli_epi16(packed, 4));
        __m128i sc = _mm_unpacklo_epi32(_mm_and_si128(raw, _mm_set1_epi8(63)),
                                        _mm_or_si128(hi, _mm_and_si128(parts, _mm_set1_epi8(15))));
        __m256i mins = _mm256_cvtepu8_epi32(_mm_srli_si128(sc, 8));
        bias = _mm256_fmadd_ps(_mm256_set1_ps(q->d * half(p + 2)),
                               _mm256_cvtepi32_ps(_mm256_mullo_epi32(mins, LOAD(q->sum))), bias);
        __m512i scales = _mm512_cvtepu8_epi32(sc);
        __m512i acc = _mm512_setzero_si512();
        for (int k = 0; k < 2; k++) {
            __m512i u = _mm512_loadu_si512(p + 16 + 64 * k);
            __m512i mask = _mm512_set1_epi8(15);
            for (int r = 0; r < 2; r++) {
                __m512i v = _mm512_and_si512(r ? _mm512_srli_epi16(u, 4) : u, mask);
                __m512i x =
                    _mm512_inserti64x4(_mm512_castsi256_si512(LOAD(q->x + 128 * k + 32 * r)),
                                       LOAD(q->x + 128 * k + 32 * r + 64), 1);
                __m512i idx =
                    _mm512_mask_add_epi32(_mm512_set1_epi32(4 * k + r), 0xff00,
                                          _mm512_set1_epi32(4 * k + r), _mm512_set1_epi32(2));
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, x);
                acc = _mm512_add_epi32(
                    acc, _mm512_mullo_epi32(prod, _mm512_permutexvar_epi32(idx, scales)));
            }
        }
        sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(q->d * half(p)), sum);
    }
    return _mm512_reduce_add_ps(sum) - total(bias);
}
static inline float wide6(const Byte *p, const Input *q, int n) {
    __m512 sum = _mm512_setzero_ps();
    for (int j = 0; j < n; j += 256, p += 210, q++) {
        __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 192)));
        __m512i high = _mm512_loadu_si512(p + 128);
        __m512i acc = _mm512_setzero_si512();
        for (int r = 0; r < 4; r++) {
            __m512i low = _mm512_inserti64x4(_mm512_castsi256_si512(LOAD(p + (r % 2) * 32)),
                                             LOAD(p + 64 + (r % 2) * 32), 1);
            if (r >= 2)
                low = _mm512_srli_epi16(low, 4);
            __m512i u =
                _mm512_or_si512(_mm512_and_si512(low, _mm512_set1_epi8(15)),
                                _mm512_and_si512(_mm512_slli_epi16(high, 4), _mm512_set1_epi8(48)));
            high = _mm512_srli_epi16(high, 2);
            __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(LOAD(q->x + 32 * r)),
                                           LOAD(q->x + 128 + 32 * r), 1);
            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, x);
            prod = _mm512_sub_epi32(
                prod, _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(32), x));
            __m512i idx =
                _mm512_add_epi32(_mm512_set1_epi32(2 * r),
                                 _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 8, 8, 8, 8, 9, 9, 9, 9));
            acc =
                _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, _mm512_permutexvar_epi32(idx, sc)));
        }
        sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(q->d * half(p + 208)), sum);
    }
    return _mm512_reduce_add_ps(sum);
}
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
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
        __m512i acc = _mm512_setzero_si512();
        for (int g = 0; g < 4; g++) {
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p + 2 + 16 * g)));
            uint64_t signs;
            int lo, hi;
            if (type == 18) {
                uint32_t a, b;
                memcpy(&a, p + 66 + g * 8, 4);
                memcpy(&b, p + 70 + g * 8, 4);
                signs = expand_signs(a) | ((uint64_t)expand_signs(b) << 32);
                lo = 1 + 2 * (a >> 28);
                hi = 1 + 2 * (b >> 28);
            } else {
                uint16_t high;
                memcpy(&high, p + 66 + 2 * g, 2);
                idx = _mm512_mask_add_epi32(idx, high, idx, _mm512_set1_epi32(256));
                memcpy(&signs, p + 74 + g * 8, 8);
                lo = 1 + 2 * (p[106 + g] & 15);
                hi = 1 + 2 * (p[106 + g] >> 4);
            }
            __m512i w = _mm512_i32gather_epi32(idx, type == 18 ? iq3xxs_grid : iq3s_grid, 4);
            __m512i x = _mm512_loadu_si512(q->x + 64 * g);
            x = _mm512_mask_sub_epi8(x, signs, _mm512_setzero_si512(), x);
            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x);
            __m512i scales = _mm512_mask_set1_epi32(_mm512_set1_epi32(lo), 0xff00, hi);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, scales));
        }
        sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc),
                              _mm512_set1_ps(q->d * half(p) * (type == 18 ? .25f : 1.f)), sum);
    }
    return _mm512_reduce_add_ps(sum);
}
#endif

// Group prompt rows by weight row so the second token can reuse cache lines.
static void project(Tensor *t, const float *x, float *out, int expert, int count) {
    int n = t->n, type = t->type;
    Input inputs[count][32];
    bool use = (type == 14 || type == 12 || type == 13 || type == 18 || type == 21 || type == 23 ||
                type == 8) &&
               n % 256 == 0;
    if (use)
        for (int b = 0; b < count; b++)
            quantize(inputs[b], x + b * n, n);
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && t->m >= 128)
    for (int r = 0; r < t->m; r++) {
        int row = expert * t->m + r;
        const Byte *p = t->p + (size_t)row * t->stride;
        for (int b = 0; b < count; b++) {
            const Input *q = inputs[b];
            if (use) {
                switch (type) {
#define KERNEL(fmt)                                                                                \
    case fmt:                                                                                      \
        out[r + b * t->m] = fast(p, fmt, q, n);                                                    \
        break
                    KERNEL(8);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                case 12:
                    out[r + b * t->m] = wide4(p, q, n);
                    break;
                case 14:
                    out[r + b * t->m] = wide6(p, q, n);
                    break;
#else
                    KERNEL(12);
                    KERNEL(14);
#endif
                    KERNEL(13);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                case 18:
                    out[r + b * t->m] = wide_iq3(p, q, n, 18);
                    break;
                case 21:
                    out[r + b * t->m] = wide_iq3(p, q, n, 21);
                    break;
#else
                    KERNEL(18);
                    KERNEL(21);
#endif
                    KERNEL(23);
#undef KERNEL
                }
            } else if (!type)
                out[r + b * t->m] = dot((const float *)p, x + b * n, n);
            else {
                float v[8192];
                unpack(t, row, v);
                out[r + b * t->m] = dot(v, x + b * n, n);
            }
        }
    }
}
void mat(Tensor *t, const float *x, float *out, int expert) { project(t, x, out, expert, 1); }
void batch_mat(Tensor *t, const float *x, float *out, int count) { project(t, x, out, 0, count); }
