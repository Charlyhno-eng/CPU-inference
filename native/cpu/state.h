#pragma once
#include "../engine.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <setjmp.h>
#include <omp.h>
enum { D = 2048, TABLE = 524288, MAX_LAYERS = 124 };
enum { LFM = 1, CPM, QWEN, DORY };
typedef unsigned char Byte;
typedef struct {
    char name[96];
    int n, m, z, type, stride;
    const Byte *p;
    void *packed;
    int packed_expert;
    bool balance_rows;
} Tensor;
typedef struct {
    char *s;
    int id;
} Entry;
typedef struct {
    float *kv, *state, *conv, *pool;
    unsigned char visits[256], calls;
} Layer;
struct MiniEngine {
    MiniOptions opt;
    int recent[64], recent_count, cursor;
    int arch, nv, pos, nt, prev[2], pending, prepared;
    int prefix_len, prefix_prev[2];
    float *prefix_state;
    Tensor tensors[1024];
    void *map[2];
    size_t size[2];
    Layer layers[MAX_LAYERS];
    Entry *vocab, *merges;
    char **piece;
    uint64_t mult[3], offset[16], mod[16];
    float *ple, *logits, *expert_results;
    int *allowed, allowed_count;
    bool cache_experts;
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
