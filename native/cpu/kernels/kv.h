#pragma once
#include "quant.h"

// Rows contain K followed by V. Only the stored representation is rounded.
static inline void kv_store(void *cache, bool half_precision, int row, int width,
                            const float *k, const float *v) {
    size_t offset = (size_t)row * 2 * width;
    if (!half_precision) {
        float *p = (float *)cache + offset;
        memcpy(p, k, width * sizeof(float));
        memcpy(p + width, v, width * sizeof(float));
        return;
    }
    _Float16 *p = (_Float16 *)cache + offset;
#ifdef __AVX512F__
    for (int j = 0; j < width; j += 16) {
        _mm256_storeu_si256((__m256i *)(p + j), _mm512_cvtps_ph(_mm512_loadu_ps(k + j), 0));
        _mm256_storeu_si256((__m256i *)(p + width + j), _mm512_cvtps_ph(_mm512_loadu_ps(v + j), 0));
    }
#else
    for (int j = 0; j < width; j += 8) {
        _mm_storeu_si128((__m128i *)(p + j), _mm256_cvtps_ph(_mm256_loadu_ps(k + j), 0));
        _mm_storeu_si128((__m128i *)(p + width + j), _mm256_cvtps_ph(_mm256_loadu_ps(v + j), 0));
    }
#endif
}

// Adjacent queries share one KV head. Expand each vector only once for
// all queries in the group. Dimensions are 128 or 256, groups up to four.
static inline void kv_attention(const _Float16 *keys, int width, const int *rows, int count,
                                const float *q, float *out, int dim, int group) {
    float scores[group][count], peak[4], total[4] = {0};
    for (int h = 0; h < group; h++) peak[h] = -INFINITY;
    for (int j = 0; j < count; j++) {
        const _Float16 *k = keys + 2 * width * (rows ? rows[j] : j);
        __m256 sums[4] = {0};
        for (int d = 0; d < dim; d += 8) {
            __m256 x = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
            for (int h = 0; h < group; h++)
                sums[h] = _mm256_fmadd_ps(x, _mm256_loadu_ps(q + h * dim + d), sums[h]);
        }
        for (int h = 0; h < group; h++) {
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(sums[h]), _mm256_extractf128_ps(sums[h], 1));
            s = _mm_hadd_ps(s, s);
            scores[h][j] = _mm_cvtss_f32(_mm_hadd_ps(s, s)) / sqrtf(dim);
            peak[h] = fmaxf(peak[h], scores[h][j]);
        }
    }
    memset(out, 0, group * dim * sizeof(float));
    for (int j = 0; j < count; j++) {
        const _Float16 *v = keys + width * (2 * (rows ? rows[j] : j) + 1);
        float weights[4];
        for (int h = 0; h < group; h++) {
            float w = expf(scores[h][j] - peak[h]);
            total[h] += w;
            weights[h] = w;
        }
        // Value lanes are independent. Keep the eight-lane key
        // reduction above unchanged to preserve its rounding order.
#ifdef __AVX512F__
        for (int d = 0; d < dim; d += 16) {
            __m512 x = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v + d)));
            for (int h = 0; h < group; h++) {
                float *y = out + h * dim + d;
                _mm512_storeu_ps(y, _mm512_fmadd_ps(_mm512_set1_ps(weights[h]), x, _mm512_loadu_ps(y)));
            }
        }
#else
        for (int d = 0; d < dim; d += 8) {
            __m256 x = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
            for (int h = 0; h < group; h++) {
                float *y = out + h * dim + d;
                _mm256_storeu_ps(y, _mm256_fmadd_ps(_mm256_set1_ps(weights[h]), x, _mm256_loadu_ps(y)));
            }
        }
#endif
    }
    for (int h = 0; h < group; h++)
        for (int d = 0; d < dim; d++) out[h * dim + d] /= total[h];
}
