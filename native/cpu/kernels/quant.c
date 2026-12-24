#include "avx2.h"
#include "avx512_k.h"
#include "avx512_iq3.h"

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

static void quantize(Input *q, const float *x, int n, int type) {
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
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        // Match the two 32-byte halves of each weight load once per input.
        if (type == 12 || type == 13 || type == 14) {
            __m256i parts[8];
            for (int k = 0; k < 8; k++)
                parts[k] = _mm256_loadu_si256((const __m256i *)(q->x + 32 * k));
            for (int k = 0; k < 8; k++) {
                int src =
                    type != 14 ? (k & 4) + (k >> 1 & 1) + 2 * (k & 1) : (k >> 1) + 4 * (k & 1);
                _mm256_storeu_si256((__m256i *)(q->x + 32 * k), parts[src]);
            }
            // Q6_K stores signed weights with a +32 offset. Fold its
            // correction into the initial dot products once for every row.
            if (type == 14)
                for (int r = 0; r < 4; r++)
                    q->correction[r] = _mm512_dpbusd_epi32(
                        _mm512_setzero_si512(), _mm512_set1_epi8(32),
                        _mm512_sub_epi8(_mm512_setzero_si512(), _mm512_load_si512(q->x + 64 * r)));
        }
#else
        (void)type;
#endif
    }
}

#include "output.h"
#include "compact.h"

static bool quantized(const Tensor *t) {
    int type = t->type;
    return (type == 14 || type == 12 || type == 13 || type == 18 || type == 21 ||
            type == 23 || type == 8) && t->n % 256 == 0;
}

// A row is independent of the OpenMP scheduling policy. Expert workers
// already own a whole matrix and never need a nested parallel region.
static void project_rows(Tensor *t, const float *x, float *out, int expert, int count,
                         const Input inputs[][32], int begin, int end) {
    int n = t->n, type = t->type;
    bool use = quantized(t);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // Keep decode separate from the prompt loop. Dispatch once for the
    // whole slice, so each kernel can retain its constants across rows.
    if (count == 1 && use) {
        const Byte *base = t->p + (size_t)expert * t->m * t->stride;
#define DECODE(fmt, kernel)                                               \
    case fmt:                                                             \
        for (int r = begin; r < end; r++) {                               \
            const Byte *p = base + (size_t)r * t->stride;                 \
            kernel;                                                       \
        }                                                                 \
        return
        switch (type) {
            DECODE(12, wide45(false, p, inputs, n, 1, out + r, 1));
            DECODE(13, wide45(true, p, inputs, n, 1, out + r, 1));
            DECODE(14, wide6(p, inputs, n, 1, out + r, 1));
            DECODE(18, out[r] = wide_iq3(p, inputs[0], n, 18));
            DECODE(21, out[r] = wide_iq3(p, inputs[0], n, 21));
            DECODE(23, out[r] = wide_iq4(p, inputs[0], n));
            DECODE(8, out[r] = fast(p, 8, inputs[0], n));
        }
#undef DECODE
    }
#endif
    for (int r = begin; r < end; r++) {
        int row = expert * t->m + r;
        const Byte *p = t->p + (size_t)row * t->stride;
        int b = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        // Share weight unpacking across four prompt tokens.
        if (use && (type == 12 || type == 13 || type == 14))
            for (; b + 4 <= count; b += 4) {
                if (type == 12)
                    wide45(false, p, inputs + b, n, 4, out + r + b * t->m, t->m);
                else if (type == 13)
                    wide45(true, p, inputs + b, n, 4, out + r + b * t->m, t->m);
                else
                    wide6(p, inputs + b, n, 4, out + r + b * t->m, t->m);
            }
#endif
        for (; b < count; b++) {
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
                    wide45(false, p, inputs + b, n, 1, out + r + b * t->m, t->m);
                    break;
                case 13:
                    wide45(true, p, inputs + b, n, 1, out + r + b * t->m, t->m);
                    break;
                case 14:
                    wide6(p, inputs + b, n, 1, out + r + b * t->m, t->m);
                    break;
#else
                    KERNEL(12);
                    KERNEL(14);
                    KERNEL(13);
#endif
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
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                case 23:
                    out[r + b * t->m] = wide_iq4(p, q, n);
                    break;
#else
                    KERNEL(23);
#endif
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

static void project(Tensor *t, const float *x, float *out, int expert, int count,
                    const Input inputs[][32]) {
    if (t->m < 128 || omp_in_parallel()) {
        project_rows(t, x, out, expert, count, inputs, 0, t->m);
        return;
    }
#pragma omp parallel
    {
        int id = omp_get_thread_num(), team = omp_get_num_threads();
        project_rows(t, x, out, expert, count, inputs, t->m * id / team, t->m * (id + 1) / team);
    }
}

void mat(Tensor *t, const float *x, float *out, int expert) {
#if defined(__GFNI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (t->compact) {
        compact_mat(t, x, out);
        return;
    }
#endif
    Input inputs[1][32];
    if (quantized(t))
        quantize(inputs[0], x, t->n, t->type);
    project(t, x, out, expert, 1, inputs);
}

void expert_mat(Tensor *t, const float *x, float *out, int count, int expert) {
    Input inputs[count][32];
    if (quantized(t))
        for (int b = 0; b < count; b++)
            quantize(inputs[b], x + b * t->n, t->n, t->type);
    project(t, x, out, expert, count, inputs);
}

void batch_mat(Tensor *t, const float *x, float *out, int count) {
    expert_mat(t, x, out, count, 0);
}

// Paired projections share an activation and, for routed layers, the expert index.
void mat_pair(Tensor *gate, Tensor *up, const float *x, float *a, float *b, int expert) {
    if (gate->compact || up->compact || gate->type != up->type
         || gate->n != up->n || gate->m != up->m) {
        mat(gate, x, a, expert);
        mat(up, x, b, expert);
        return;
    }
    Input inputs[1][32];
    if (quantized(gate))
        quantize(inputs[0], x, gate->n, gate->type);
    if (omp_in_parallel()) {
        project_rows(gate, x, a, expert, 1, inputs, 0, gate->m);
        project_rows(up, x, b, expert, 1, inputs, 0, up->m);
        return;
    }
#pragma omp parallel
    {
        int id = omp_get_thread_num(), team = omp_get_num_threads();
        int start = gate->m * id / team, end = gate->m * (id + 1) / team;
        project_rows(gate, x, a, expert, 1, inputs, start, end);
        project_rows(up, x, b, expert, 1, inputs, start, end);
    }
}
