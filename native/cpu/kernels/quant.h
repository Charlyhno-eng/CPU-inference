#pragma once
#include <immintrin.h>
#include "../state.h"

void unpack(Tensor *t, int row, float *out);
void mat(Tensor *t, const float *x, float *out, int expert);
void mat_pair(Tensor *gate, Tensor *up, const float *x, float *a, float *b, int expert);
void expert_mat(Tensor *t, const float *x, float *out, int count, int expert);
void batch_mat(Tensor *t, const float *x, float *out, int count);

static inline float dot(const float *a, const float *b, int n) {
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

void selected_rows(Tensor *, const float *, float *, const int *, int);
typedef struct {
    _Alignas(64) int8_t x[256];
    float d;
    union {
        int sum[8];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i correction[4];
#endif
    };
} Input;

typedef struct { Input g[1][32], u[1][32]; } PairInput;
void prepare_pair(Tensor *, Tensor *, const float *, PairInput *);
void prepared_pair(Tensor *, Tensor *, const float *, float *, float *, int, const PairInput *);
bool pack_projection(Tensor *, int);
void grouped_projections(Tensor **, float **, const float *, int, int);
bool dense_ffn(Tensor *, Tensor *, Tensor *, const float *, float *);
