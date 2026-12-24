#pragma once
#include "avx512_k.h"

// Two-stage vocabulary projection. Only the screening pass uses
// two-bit weights. Candidates are scored again from the original Q6_K rows.
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
enum { OUTPUT_BLOCKS = D / 256, SCREEN_ROWS = 1024, KEEP = 32 };
typedef struct {
    Byte code[OUTPUT_BLOCKS][64];
    float scale[OUTPUT_BLOCKS];
} ScreenRow;

void prepare_output(Tensor *t, atomic_bool *cancel) {
    const char *enabled = getenv("CPU_FAST_OUTPUT");
    if ((enabled && strcmp(enabled, "1")) || t->type != 14 || t->n != D)
        return;
    ScreenRow *rows = malloc((size_t)t->m * sizeof(*rows));
    if (!rows)
        return;
    t->packed = rows;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < t->m; r++) {
        if (atomic_load(cancel))
            continue;
        float w[D];
        unpack(t, r, w);
        ScreenRow *row = rows + r;
        for (int b = 0; b < OUTPUT_BLOCKS; b++) {
            const float *v = w + b * 256;
            float rms = sqrtf(dot(v, v, 256) / 256);
            // Four symmetric levels, with the outer bins starting at one RMS.
            row->scale[b] = rms;
            for (int k = 0; k < 64; k++) {
                unsigned code = 0;
                for (int g = 0; g < 4; g++) {
                    float f = v[k + 64 * g];
                    unsigned level = (f > -rms) + (f > 0) + (f > rms);
                    code |= level << (2 * g);
                }
                row->code[b][k] = code;
            }
        }
    }
}

static inline float screen_dot(const ScreenRow *row, const Input *q, const float *offset) {
    __m512 sum = _mm512_setzero_ps();
    float bias = 0;
    for (int b = 0; b < OUTPUT_BLOCKS; b++) {
        __m512i codes = _mm512_loadu_si512(row->code[b]);
        __m512i acc = _mm512_setzero_si512();
        for (int g = 0; g < 4; g++) {
            __m512i u = _mm512_and_si512(codes, _mm512_set1_epi8(3));
            acc = _mm512_dpbusd_epi32(acc, u, _mm512_load_si512(q[b].x + 64 * g));
            codes = _mm512_srli_epi16(codes, 2);
        }
        sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(row->scale[b] * q[b].d), sum);
        bias += row->scale[b] * offset[b];
    }
    return _mm512_reduce_add_ps(sum) - bias;
}

// Maintain a min-heap of row indices for each fixed vocabulary slice.
// Fixed slices keep the candidate set independent of the thread count.
static void offer(int *heap, int size, int row, const float *scores) {
    int pos = 0;
    while (2 * pos + 1 < size) {
        int child = 2 * pos + 1;
        if (child + 1 < size && scores[heap[child + 1]] < scores[heap[child]])
            child++;
        if (scores[row] <= scores[heap[child]])
            break;
        heap[pos] = heap[child];
        pos = child;
    }
    heap[pos] = row;
}

static void screen_output(Tensor *t, const float *x, float *out, const int *specials, int ns) {
    Input natural[OUTPUT_BLOCKS], exact[1][32];
    float offset[OUTPUT_BLOCKS];
    quantize(natural, x, D, 8);
    quantize(exact[0], x, D, 14);
    for (int b = 0; b < OUTPUT_BLOCKS; b++) {
        int sum = 0;
        for (int k = 0; k < 8; k++)
            sum += natural[b].sum[k];
        offset[b] = 1.5f * sum * natural[b].d;
    }
    const ScreenRow *rows = t->packed;
#pragma omp parallel for schedule(static)
    for (int first = 0; first < t->m; first += SCREEN_ROWS) {
        int end = first + SCREEN_ROWS < t->m ? first + SCREEN_ROWS : t->m;
        int heap[KEEP], size = 0;
        for (int r = first; r < end; r++) {
            out[r] = screen_dot(rows + r, natural, offset);
            if (size < KEEP) {
                int pos = size++;
                while (pos && out[heap[(pos - 1) / 2]] > out[r]) {
                    heap[pos] = heap[(pos - 1) / 2];
                    pos = (pos - 1) / 2;
                }
                heap[pos] = r;
            } else if (out[r] > out[heap[0]])
                offer(heap, size, r, out);
        }
        for (int r = first; r < end; r++)
            out[r] = -1e30f;
        for (int j = 0; j < size; j++) {
            int r = heap[j];
            wide6(t->p + (size_t)r * t->stride, exact, D, 1, out + r, 1);
        }
    }
    for (int j = 0; j < ns; j++) {
        int r = specials[j];
        if (r >= 0 && r < t->m)
            wide6(t->p + (size_t)r * t->stride, exact, D, 1, out + r, 1);
    }
}
#else
void prepare_output(Tensor *t, atomic_bool *cancel) {
    (void)t;
    (void)cancel;
}
#endif

void output_mat(Tensor *t, const float *x, float *out, const int *specials, int ns) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (t->packed) {
        screen_output(t, x, out, specials, ns);
        return;
    }
#else
    (void)specials;
    (void)ns;
#endif
    mat(t, x, out, 0);
}
