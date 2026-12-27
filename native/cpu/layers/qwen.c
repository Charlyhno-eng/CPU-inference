#include "ops.h"

// Hyper-connections keep four residual streams. The final reduction has no injection.
static void grouped(float *y, const float *x, const float *w) {
    for (int h = 0; h < 4 * D; h += D)
        norm(y + h, x + h, w + h, D);
}
void qwen_mix(int i, int part, float *x, float *out, float *inj) {
    float a[4 * D], b[4 * D], lo[260];
    grouped(a, x, i < 0 ? W("output_hc_norm") : part ? W("hc_ffn_norm") : W("hc_attn_norm"));
    mat(i < 0  ? T("output_hc_down")
        : part ? T("hc_ffn_down_inject")
               : T("hc_attn_down_inject"),
        a, lo, 0);
    if (inj)
        memcpy(inj, lo + 256, 16);
    for (int j = 0; j < 256; j++)
        lo[j] = silu(lo[j] * .25f);
    mat(i < 0 ? T("output_hc_up") : part ? T("hc_ffn_up") : T("hc_attn_up"), lo, b, 0);
    memset(out, 0, D * 4);
    for (int j = 0; j < 4 * D; j++)
        out[j % D] += .25f * a[j] * sigmoid(b[j]);
}
// The second shard is a sparse n-gram lookup table, never loaded as a dense matrix.
void qwen_ple(int id, float *x) {
    int i = 1;
    float emb[D], key[4 * D], q[4 * D], v[D];
    Tensor *table = tensor(-1, "per_layer_token_embd.weight");
    uint64_t mix = M->mult[0] * id;
    for (int h = 0; h < 16; h++) {
        if (!(h % 8))
            mix ^= M->mult[1 + h / 8] * M->prev[h / 8];
        int row = M->offset[h] + mix % M->mod[h];
        unpack(table, row, emb + h * 128);
    }
    M->prev[1] = id == 248044 ? 248044 : M->prev[0];
    M->prev[0] = id;
    MV("ple_key", emb, key);
    MV("ple_value", emb, v);
    grouped(key, key, W("ple_norm_key"));
    grouped(q, x, W("ple_norm_query"));
    for (int h = 0; h < 4 * D; h += D) {
        float s = dot(q + h, key + h, D) / sqrtf(D);
        float w = sigmoid(copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s));
        for (int j = 0; j < D; j++)
            q[h + j] = w * v[j];
    }
    grouped(key, q, W("ple_norm_conv"));
    float *hist = M->ple;
    memcpy(hist + (M->pos % 10) * 4 * D, key, sizeof key);
    const _Float16 *w = (const _Float16 *)T("ple_conv1d")->p;
    for (int j = 0; j < 4 * D; j++) {
        float sum = 0;
        for (int l = 0; l < 4; l++)
            sum += (float)w[4 * j + l] * hist[((M->pos + 1 + 3 * l) % 10) * 4 * D + j];
        x[j] += q[j] + silu(sum);
    }
}
static void delta_step(int i, float *mix, const float *ba, float *y) {
    Layer *layer = M->layers + i;
    const float *conv = W("ssm_conv1d"), *a = (const float *)tensor(i, "ssm_a")->p,
                *dt = (const float *)tensor(i, "ssm_dt.bias")->p, *w = W("ssm_norm");
#pragma omp parallel for schedule(static)
    for (int j = 0; j < 8192; j++) {
        float *v = layer->conv + 4 * j;
        v[0] = v[1];
        v[1] = v[2];
        v[2] = v[3];
        v[3] = mix[j];
        mix[j] = silu(dot(v, conv + 4 * j, 4));
    }
    for (int j = 0; j < 4096; j += 128) {
        float f = 1 / sqrtf(dot(mix + j, mix + j, 128) + 1e-6f);
        for (int r = 0; r < 128; r++)
            mix[j + r] *= f;
    }
#pragma omp parallel for
    for (int h = 0; h < 32; h++) {
        float *q = mix + 128 * (h % 16), *k = q + 2048, *v = mix + 4096 + h * 128,
              *z = mix + 8192 + h * 128;
        float alpha = ba[32 + h] + dt[h],
              decay = expf(a[h] * (alpha > 20 ? alpha : log1pf(expf(alpha)))),
              beta = sigmoid(ba[h]);
        // Unroll independent rows without reassociating either dot product.
#pragma GCC unroll 4
        for (int r = 0; r < 128; r++) {
            float *state = layer->state + (128 * h + r) * 128;
            float corr = beta * (v[r] - decay * dot(state, k, 128));
            float s = 0;
#pragma omp simd reduction(+ : s)
            for (int l = 0; l < 128; l++) {
                state[l] = decay * state[l] + corr * k[l];
                s += state[l] * q[l];
            }
            y[128 * h + r] = s / sqrtf(128);
        }
        norm(y + h * 128, y + h * 128, w, 128);
        for (int r = 0; r < 128; r++)
            y[h * 128 + r] *= sigmoid(z[r]);
    }
}

// Project the prompt together, but update the recurrent state in order.
void qwen_delta(int i, float *x, float *out, int count) {
    float mix[count * 12288], ba[count * 64], y[count * 4096];
    if (count == 1) {
        Tensor *weights[] = {T("attn_qkv_gate"), T("ssm_beta_alpha")};
        float *outputs[] = {mix, ba};
        attention_projections(weights, outputs, x, 2);
    } else {
        batch_mat(T("attn_qkv_gate"), x, mix, count);
        batch_mat(T("ssm_beta_alpha"), x, ba, count);
    }
    for (int t = 0; t < count; t++)
        delta_step(i, mix + t * 12288, ba + t * 64, y + t * 4096);
    batch_mat(T("ssm_out"), y, out, count);
}

typedef struct {
    float score;
    int index;
} Pool;
static int highest(const void *a, const void *b) {
    const Pool *x = a, *y = b;
    return x->score > y->score ? -1 : x->score < y->score ? 1 : x->index - y->index;
}
static void index_position(float *x, const float *w, int pos) {
    norm(x, x, w, 128);
    for (int j = 0; j < 32; j++) {
        float phase = pos * powf(1e7f, -j / 32.f), c = cosf(phase), s = sinf(phase);
        float a = x[j], b = x[j + 32];
        x[j] = a * c - b * s;
        x[j + 32] = a * s + b * c;
    }
}
// Rank complete four-token blocks. The current unfinished block is always visible.
int qwen_select(int i, float *x, int *rows) {
    int pos = M->pos, blocks = (pos + 1) / 4;
    float *pool = M->layers[i].pool + (pos / 4) * 128;
    float key[128];
    MV("indexer.k_proj", x, key);
    if (pos % 4 == 0)
        memset(pool, 0, sizeof key);
    for (int j = 0; j < 128; j++)
        pool[j] += .25f * key[j];
    if (pos % 4 == 3)
        index_position(pool, W("indexer.k_norm"), pos - 3);
    if (blocks <= 512)
        return 0;
    float q[512];
    MV("indexer.q_proj", x, q);
    for (int h = 0; h < 4; h++)
        index_position(q + h * 128, W("indexer.q_norm"), pos);
    Pool rank[blocks];
    for (int b = 0; b < blocks; b++) {
        float score = 0;
        for (int h = 0; h < 4; h++)
            score += fmaxf(0, dot(q + h * 128, M->layers[i].pool + b * 128, 128));
        rank[b] = (Pool){score, b};
    }
    qsort(rank, blocks, sizeof(Pool), highest);
    int n = 0;
    for (int b = 0; b < 512; b++)
        for (int j = 0; j < 4; j++)
            rows[n++] = 4 * rank[b].index + j;
    for (int j = blocks * 4; j <= pos; j++)
        rows[n++] = j;
    return n;
}
