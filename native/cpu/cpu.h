#pragma once
#include "../engine.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <setjmp.h>
#include <immintrin.h>
#include <omp.h>
enum { D = 2048, TABLE = 524288 };
enum { LFM = 1, CPM, QWEN };
typedef unsigned char Byte;
typedef struct {
    char name[96];
    int n, m, z, type, stride;
    const Byte *p;
} Tensor;
typedef struct {
    char *s;
    int id;
} Entry;
typedef struct {
    float *kv, *state, *conv, *pool;
} Layer;
struct MiniEngine {
    MiniOptions opt;
    int recent[64], recent_count, cursor;
    int arch, nv, pos, nt, prev[2], pending;
    Tensor tensors[1024];
    void *map[2];
    size_t size[2];
    Layer layers[40];
    Entry *vocab, *merges;
    char **piece;
    uint64_t mult[3], offset[16], mod[16];
    float *ple, *logits;
    MiniProgress progress;
    void *data;
    jmp_buf fail;
};
typedef MiniEngine Model;
extern Model *model;
#define M model
#define REQUIRE(x)                                                                                 \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "Unsupported GGUF: %s (%s:%d)\n", #x, __FILE__, __LINE__);             \
            longjmp(M->fail, 1);                                                                   \
        }                                                                                          \
    } while (0)
Tensor *tensor(int i, const char *name);
void load_model(const char *path, int shard);
int encode(const char *text, int *ids);
int special(const char *s);
void unpack(Tensor *t, int row, float *out);
void mat(Tensor *t, const float *x, float *out, int expert);
void forward(const int *ids, int count, bool logits, atomic_bool *cancel);
static inline float dot(const float *a, const float *b, int n) {
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}
static inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
static inline float silu(float x) { return x * sigmoid(x); }
void norm(float *out, const float *x, const float *w, int n);
void qwen_mix(int i, int part, float *x, float *out, float *inj);
void qwen_delta(int i, float *x, float *out);
void qwen_ple(int id, float *x);
#define T(s) tensor(i, s ".weight")
#define W(s) ((const float *)T(s)->p)
#define MV(s, x, y) mat(T(s), x, y, 0)
void validate_layout(void);
int qwen_select(int i, float *x, int *rows);
void batch_mat(Tensor *t, const float *x, float *out, int count);
int choose(Model *m);
