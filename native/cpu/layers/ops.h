#pragma once
#include "../model/model.h"
#include "../kernels/quant.h"

#define MV(s, x, y) mat(T(s), x, y, 0)

static inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
static inline float silu(float x) { return x * sigmoid(x); }
void norm(float *out, const float *x, const float *w, int n);

void qwen_mix(int i, int part, float *x, float *out, float *inj);
void qwen_delta(int i, float *x, float *out, int count);
void qwen_ple(int id, float *x);
int qwen_select(int i, float *x, int *rows);
