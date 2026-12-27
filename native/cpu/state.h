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
    uint32_t offset;
    int id;
} Entry;
typedef struct {
    unsigned mask;
    char *strings;
    Entry slots[];
} TokenTable;
typedef struct {
    void *kv;
    float *state, *conv, *pool;
    unsigned char visits[256], calls;
} Layer;
typedef struct {
    Tensor *attn_gate;
    Tensor *attn_k;
    Tensor *attn_k_norm;
    Tensor *attn_norm;
    Tensor *attn_output;
    Tensor *attn_q;
    Tensor *attn_q_norm;
    Tensor *attn_qkv_gate;
    Tensor *attn_v;
    Tensor *exp_probs_b_bias;
    Tensor *ffn_down;
    Tensor *ffn_down_exps;
    Tensor *ffn_down_shexp;
    Tensor *ffn_gate;
    Tensor *ffn_gate_exps;
    Tensor *ffn_gate_inp;
    Tensor *ffn_gate_inp_shexp;
    Tensor *ffn_gate_shexp;
    Tensor *ffn_norm;
    Tensor *ffn_up;
    Tensor *ffn_up_exps;
    Tensor *ffn_up_shexp;
    Tensor *hc_attn_down_inject;
    Tensor *hc_attn_norm;
    Tensor *hc_attn_up;
    Tensor *hc_ffn_down_inject;
    Tensor *hc_ffn_norm;
    Tensor *hc_ffn_up;
    Tensor *indexer_k_norm;
    Tensor *indexer_k_proj;
    Tensor *indexer_q_norm;
    Tensor *indexer_q_proj;
    Tensor *output;
    Tensor *output_hc_down;
    Tensor *output_hc_norm;
    Tensor *output_hc_up;
    Tensor *output_norm;
    Tensor *per_layer_token_embd;
    Tensor *ple_conv1d;
    Tensor *ple_key;
    Tensor *ple_norm_conv;
    Tensor *ple_norm_key;
    Tensor *ple_norm_query;
    Tensor *ple_value;
    Tensor *post_attention_norm;
    Tensor *post_ffw_norm;
    Tensor *rope_freqs;
    Tensor *shortconv_conv;
    Tensor *shortconv_in_proj;
    Tensor *shortconv_out_proj;
    Tensor *ssm_a;
    Tensor *ssm_beta_alpha;
    Tensor *ssm_conv1d;
    Tensor *ssm_dt_bias;
    Tensor *ssm_norm;
    Tensor *ssm_out;
    Tensor *token_embd;
} LayerWeights;
struct MiniEngine {
    LayerWeights weights[41];
    MiniOptions opt;
    int prompt_threads;
    int recent[64], recent_count, cursor;
    int arch, nv, pos, nt, prev[2], pending, prepared;
    int prefix_len, prefix_prev[2];
    float *prefix_state;
    Tensor tensors[1024];
    void *map[2];
    size_t size[2];
    Layer layers[MAX_LAYERS];
    TokenTable *vocab, *merges;
    char **piece;
    uint64_t mult[3], offset[16], mod[16];
    float *ple, *logits, *expert_results;
    int *allowed, allowed_count;
    bool cache_experts, kv_fp16;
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
