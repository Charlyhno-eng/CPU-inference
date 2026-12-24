#pragma once
#include "blocks.h"

// Optional LFM decode cache inspired by LFM3ngine. Each lane is an output
// row. Store 32 three-bit codes and one signed FP16 scale per row.
// The prompt path always uses the source GGUF.
#if defined(__GFNI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
typedef struct {
    uint32_t bits[3][16];
    uint16_t scale[16];
} CompactTile;

// Assign the extra negative level to the largest magnitude. Fit the scale
// to the rounded codes, then round the weights again with the fitted scale.
static void fit_group(CompactTile *tile, int lane, const float *v) {
    __m512 x = _mm512_loadu_ps(v), y = _mm512_loadu_ps(v + 16);
    float lo = _mm512_reduce_min_ps(_mm512_min_ps(x, y));
    float hi = _mm512_reduce_max_ps(_mm512_max_ps(x, y));
    float step = (hi > -lo ? -hi : -lo) * .25f;
    __m512 a, b;
    for (int pass = 0; pass < 2; pass++) {
        __m512 inv = _mm512_set1_ps(step ? 1.f / step : 0.f);
        __m512 lower = _mm512_set1_ps(-4), upper = _mm512_set1_ps(3);
        a = _mm512_roundscale_ps(_mm512_min_ps(upper, _mm512_max_ps(lower, x * inv)), 0);
        b = _mm512_roundscale_ps(_mm512_min_ps(upper, _mm512_max_ps(lower, y * inv)), 0);
        if (!pass) {
            float norm = _mm512_reduce_add_ps(a * a + b * b);
            if (norm)
                step = _mm512_reduce_add_ps(a * x + b * y) / norm;
        }
    }
    tile->scale[lane] = _cvtss_sh(step, 0);
    uint32_t code[8];
    _mm_storeu_si128((__m128i *)code, _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(a + _mm512_set1_ps(4))));
    _mm_storeu_si128((__m128i *)(code + 4), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(b + _mm512_set1_ps(4))));
    // Six codes occupy the low six bits of the three planes. Split each
    // of the other two codes across its own plane and the third one.
    for (int g = 0; g < 3; g++)
        tile->bits[g][lane] = code[2*g] | (code[2*g+1] << 3);
    tile->bits[0][lane] |= (code[6] & 0x03030303u) << 6;
    tile->bits[1][lane] |= (code[7] & 0x03030303u) << 6;
    tile->bits[2][lane] |= ((code[6] & 0x04040404u) << 4) | ((code[7] & 0x04040404u) << 5);
}

void prepare_compact(Tensor *t, atomic_bool *cancel) {
    if ((t->type != 12 && t->type != 14) || t->m < D || t->m % 16 ||
        t->n % 256 || t->n > 8192 || t->z != 1 || !strcmp(t->name, "token_embd.weight"))
        return;
    int groups = t->n / 32;
    CompactTile *cache = malloc((size_t)(t->m / 16) * groups * sizeof(*cache));
    if (!cache)
        return;
    t->compact = cache;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < t->m; r += 16) {
        if (atomic_load(cancel))
            continue;
        CompactTile *tiles = cache + (r / 16) * groups;
        for (int l = 0; l < 16; l++) {
            float row[8192];
            unpack(t, r + l, row);
            for (int j = 0; j < groups; j++)
                fit_group(tiles + j, l, row + j * 32);
        }
    }
}

static void compact_mat(Tensor *t, const float *x, float *out) {
    Input input[32];
    quantize(input, x, t->n, 8);
    int blocks = t->n / 256;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < t->m; r += 16) {
        const CompactTile *tile = (const CompactTile *)t->compact + (r / 16) * blocks * 8;
        __m512 sum = _mm512_setzero_ps();
        for (int b = 0; b < blocks; b++) {
            __m512 subtotal = _mm512_setzero_ps();
            for (int j = 0; j < 8; j++, tile++) {
                __m512i planes[3];
                for (int k = 0; k < 3; k++)
                    planes[k] = _mm512_loadu_si512(tile->bits[k]);
                __m512i prod = _mm512_set1_epi32(-4 * input[b].sum[j]);
                const int8_t *v = input[b].x + 32 * j;
#pragma GCC unroll 8
                for (int g = 0; g < 8; g++) {
                    __m512i codes;
                    if (g < 6) {
                        __m512i map = _mm512_set1_epi64(0x0102040000000000ULL << (3 * (g % 2)));
                        codes = _mm512_gf2p8affine_epi64_epi8(planes[g / 2], map, 0);
                    } else {
                        __m512i map = _mm512_set1_epi64(0x0000400000000000ULL << (g - 6));
                        __m512i bit = _mm512_gf2p8affine_epi64_epi8(planes[2], map, 0);
                        __m512i pair = _mm512_gf2p8affine_epi64_epi8(
                            planes[g - 6], _mm512_set1_epi64(0x4080000000000000ULL), 0);
                        codes = _mm512_or_si512(bit, pair);
                    }
                    __m512i values = _mm512_broadcastd_epi32(_mm_loadu_si32(v + 4 * g));
                    prod = _mm512_dpbusd_epi32(prod, codes, values);
                }
                __m512 scale = _mm512_cvtph_ps(LOAD(tile->scale));
                subtotal = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(prod), subtotal);
            }
            sum = _mm512_fmadd_ps(subtotal, _mm512_set1_ps(input[b].d), sum);
        }
        _mm512_storeu_ps(out + r, sum);
    }
}
#else
void prepare_compact(Tensor *t, atomic_bool *cancel) {
    (void)t;
    (void)cancel;
}
#endif
