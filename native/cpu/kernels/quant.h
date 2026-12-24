#pragma once
#include "../state.h"

void prepare_compact(Tensor *t, atomic_bool *cancel);
void prepare_output(Tensor *t, atomic_bool *cancel);
void output_mat(Tensor *t, const float *x, float *out, const int *specials, int ns);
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
