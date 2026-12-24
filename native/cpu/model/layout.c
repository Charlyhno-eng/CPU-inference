#include "model.h"

// Validate every row read by the fixed-size CPU kernels before entering OpenMP.
// A matching architecture name alone is insufficient to identify a GGUF layout.
static void check(Tensor *t, int n, int rows, int experts) {
    REQUIRE(t->n == n && t->m == rows && t->z == experts);
    if (rows == 1)
        REQUIRE(t->type == 0);
    else if (t->type != 0 && t->type != 30)
        REQUIRE(n % 256 == 0 || ((t->type == 8 || t->type == 20) && n % 32 == 0));
}
#define MATRIX(s, n, m) check(T(s), n, m, 1)
#define VECTOR(s, n) MATRIX(s, n, 1)
static void mixer(int i, int part) {
    check(part ? T("hc_ffn_norm") : T("hc_attn_norm"), 8192, 1, 1);
    check(part ? T("hc_ffn_down_inject") : T("hc_attn_down_inject"), 8192, 260, 1);
    check(part ? T("hc_ffn_up") : T("hc_attn_up"), 256, 8192, 1);
}
void validate_layout(void) {
    bool l = M->arch == LFM, q = M->arch == QWEN;
    int i = -1;
    REQUIRE(M->nv == (q ? 248320 : l ? 128000 : 130560));
    MATRIX("token_embd", D, M->nv);
    if (!l)
        MATRIX("output", D, M->nv);
    if (l)
        VECTOR("rope_freqs", 64);
    if (q) {
        MATRIX("per_layer_token_embd", 128, 160003584);
        VECTOR("output_hc_norm", 8192);
        MATRIX("output_hc_down", 8192, 256);
        MATRIX("output_hc_up", 256, 8192);
    } else
        VECTOR("output_norm", D);
    for (i = 0; i < (l ? 24 : q ? 40 : 28); i++) {
        if (q) {
            mixer(i, 0);
            mixer(i, 1);
            if (i == 1) {
                MATRIX("ple_key", D, 8192);
                MATRIX("ple_value", D, D);
                VECTOR("ple_norm_conv", 8192);
                VECTOR("ple_norm_key", 8192);
                VECTOR("ple_norm_query", 8192);
                Tensor *w = T("ple_conv1d");
                REQUIRE(w->type == 1 && w->n == 4 && w->m == 8192);
            }
        } else {
            VECTOR("attn_norm", D);
            VECTOR("ffn_norm", D);
            if (l) {
                VECTOR("post_attention_norm", D);
                VECTOR("post_ffw_norm", D);
            }
        }
        if (l && (i == 0 || i % 2)) {
            MATRIX("shortconv.in_proj", D, D * 3);
            MATRIX("shortconv.out_proj", D, D);
            MATRIX("shortconv.conv", 7, D);
            REQUIRE(T("shortconv.conv")->type == 0);
        } else if (q && i % 4 != 3) {
            MATRIX("attn_qkv_gate", D, 12288);
            MATRIX("ssm_beta_alpha", D, 64);
            MATRIX("ssm_conv1d", 4, 8192);
            REQUIRE(T("ssm_conv1d")->type == 0);
            check(tensor(i, "ssm_dt.bias"), 32, 1, 1);
            check(tensor(i, "ssm_a"), 32, 1, 1);
            VECTOR("ssm_norm", 128);
            MATRIX("ssm_out", 4096, D);
        } else {
            MATRIX("attn_q", D, q ? 8192 : l ? D : 4096);
            MATRIX("attn_k", D, q || l ? 512 : 256);
            MATRIX("attn_v", D, q || l ? 512 : 256);
            MATRIX("attn_output", l ? D : 4096, D);
            if (!q)
                MATRIX("attn_gate", D, l ? 16 : 4096);
            if (q || l) {
                if (q) {
                    MATRIX("indexer.q_proj", D, 512);
                    MATRIX("indexer.k_proj", D, 128);
                    VECTOR("indexer.q_norm", 128);
                    VECTOR("indexer.k_norm", 128);
                }
                VECTOR("attn_q_norm", q ? 256 : 128);
                VECTOR("attn_k_norm", q ? 256 : 128);
            }
        }
        if (l || (!q && !i)) {
            int hidden = l ? 7680 : 8192;
            MATRIX("ffn_gate", D, hidden);
            MATRIX("ffn_up", D, hidden);
            MATRIX("ffn_down", hidden, D);
        } else {
            int experts = q ? 256 : 160;
            MATRIX("ffn_gate_inp", D, experts);
            if (q)
                VECTOR("ffn_gate_inp_shexp", D);
            else
                check(tensor(i, "exp_probs_b.bias"), 160, 1, 1);
            check(T("ffn_gate_exps"), D, 512, experts);
            check(T("ffn_up_exps"), D, 512, experts);
            check(T("ffn_down_exps"), 512, D, experts);
            MATRIX("ffn_gate_shexp", D, 512);
            MATRIX("ffn_up_shexp", D, 512);
            MATRIX("ffn_down_shexp", 512, D);
        }
    }
}
