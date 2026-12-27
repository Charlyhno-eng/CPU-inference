#include "avx2.h"
#include "avx512_k.h"
#include "tiles.h"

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

static bool quantized(const Tensor *t) {
    int type = t->type;
    return (type == 14 || type == 12 || type == 13 || type == 18 || type == 21 ||
            type == 23 || type == 8) && t->n % 256 == 0;
}

// One slot per tensor, populated only between parallel regions.
bool pack_projection(Tensor *t, int expert) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    int size = tile_bytes(t->type);
    if (!size || t->n % 256 || t->m % 4 || expert < 0 || expert >= t->z)
        return false;
    if (t->packed && t->packed_expert == expert)
        return true;
    if (!t->packed)
        t->packed = malloc((size_t)t->m * (t->n / 256) * size);
    if (!t->packed)
        return false;
    pack_rows(t, expert, t->packed);
    t->packed_expert = expert;
    return true;
#else
    (void)t;
    (void)expert;
    return false;
#endif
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
        if (type == 8)
            for (; begin + 2 <= end; begin += 2)
                two_q8(base + (size_t)begin * t->stride, t->stride, inputs[0], n, out + begin);
        if (t->packed && t->packed_expert == expert && begin % 4 == 0) {
            const Byte *packed = t->packed;
#define TILES(fmt)                                                                        \
    case fmt:                                                                             \
        for (; begin + 4 <= end; begin += 4)                                              \
            four_rows(packed + (size_t)begin * (n / 256) * tile_bytes(fmt), inputs[0],    \
                      out + begin, n / 256, fmt);                                         \
        break
            switch (type) {
                TILES(12);
                TILES(14);
                TILES(18);
                TILES(21);
            }
#undef TILES
        }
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
    // A browser sharing a core can delay its entire static slice. Keep
    // contiguous runs for prefetching and never split a dot product.
    if (t->balance_rows && count == 1 && t->m >= 1024 && !omp_in_parallel()) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int r = 0; r < t->m; r += 64)
            project_rows(t, x, out, expert, count, inputs, r, r + 64 < t->m ? r + 64 : t->m);
        return;
    }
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
    if (gate->type != up->type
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
    if (!gate->balance_rows) {
#pragma omp parallel
        {
            int id = omp_get_thread_num(), team = omp_get_num_threads();
            int start = gate->m * id / team, end = gate->m * (id + 1) / team;
            project_rows(gate, x, a, expert, 1, inputs, start, end);
            project_rows(up, x, b, expert, 1, inputs, start, end);
        }
        return;
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int start = 0; start < gate->m; start += 64) {
        int end = start + 64 < gate->m ? start + 64 : gate->m;
        project_rows(gate, x, a, expert, 1, inputs, start, end);
        project_rows(up, x, b, expert, 1, inputs, start, end);
    }
}

// A grammar can enumerate the full legal set. The caller only reads those logits.
void selected_rows(Tensor *t, const float *x, float *out, const int *ids, int count) {
    Input input[1][32];
    if (quantized(t))
        quantize(input[0], x, t->n, t->type);
    for (int j = 0; j < count; ++j)
        project_rows(t, x, out, 0, 1, input, ids[j], ids[j] + 1);
}

// The routed experts all see the same activation. The caller owns this
// read-only scratch for one layer and reduces the results in route order.
void prepare_pair(Tensor *gate, Tensor *up, const float *x, PairInput *pair) {
    if (quantized(gate))
        quantize(pair->g[0], x, gate->n, gate->type);
    if (up->type != gate->type && quantized(up))
        quantize(pair->u[0], x, up->n, up->type);
}

void prepared_pair(Tensor *gate, Tensor *up, const float *x, float *a, float *b,
                   int expert, const PairInput *pair) {
    project_rows(gate, x, a, expert, 1, pair->g, 0, gate->m);
    project_rows(up, x, b, expert, 1, gate->type == up->type ? pair->g : pair->u, 0, up->m);
}

// All projections use the same normalized input. Reuse its quantization
// when formats match and pay one parallel region for the entire group.
void grouped_projections(Tensor **weights, float **outputs, const float *x, int count, int tokens) {
    Input input[count][tokens][32];
    int source[4];
    for (int j = 0; j < count; ++j) {
        Tensor *t = weights[j];
        int k = 0;
        while (k < j && weights[k]->type != t->type) ++k;
        source[j] = k;
        if (k == j && quantized(t))
            for (int b = 0; b < tokens; b++)
                quantize(input[k][b], x + b * t->n, t->n, t->type);
    }
#pragma omp parallel
    {
        int id = omp_get_thread_num(), team = omp_get_num_threads();
        for (int j = 0; j < count; ++j) {
            Tensor *t = weights[j];
            project_rows(t, x, outputs[j], 0, tokens, input[source[j]],
                         t->m * id / team, t->m * (id + 1) / team);
        }
    }
}

// Dense decode only. Each block owns a complete activation quantization
// group. The implicit barrier makes every group visible to the down rows.
bool dense_ffn(Tensor *gate, Tensor *up, Tensor *down, const float *x, float *out) {
    if (gate->n != D || up->n != D || gate->m != up->m || gate->m != down->n ||
        gate->m > 8192 || gate->m % 256 || down->m != D || gate->type != up->type ||
        !quantized(gate) || !quantized(down))
        return false;
    Input input[1][32], hidden[1][32];
    float a[8192];
    quantize(input[0], x, gate->n, gate->type);
#pragma omp parallel
    {
        float b[8192];
#pragma omp for schedule(dynamic, 1)
        for (int start = 0; start < gate->m; start += 256) {
            project_rows(gate, x, a, 0, 1, input, start, start + 256);
            project_rows(up, x, b, 0, 1, input, start, start + 256);
            for (int j = start; j < start + 256; ++j)
                a[j] = a[j] * (1.f / (1.f + expf(-a[j]))) * b[j];
            quantize(hidden[0] + start / 256, a + start, 256, down->type);
        }
#pragma omp for schedule(dynamic, 1) nowait
        for (int start = 0; start < down->m; start += 64)
            project_rows(down, a, out, 0, 1, hidden, start, start + 64);
    }
    return true;
}
