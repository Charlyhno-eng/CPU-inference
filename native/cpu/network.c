#include "cpu.h"
void norm(float *out, const float *x, const float *w, int n) {
    float a = 1.f / sqrtf(dot(x, x, n) / n + (M->arch == LFM ? 1e-5f : 1e-6f));
    for (int j = 0; j < n; j++)
        out[j] = a * x[j] * w[j];
}
static void shortconv(int i, float *x, float *out) {
    float p[3 * D];
    MV("shortconv.in_proj", x, p);
    float *history = M->layers[i].conv;
    const float *w = W("shortconv.conv");
    for (int j = 0; j < D; j++) {
        float *v = history + 7 * j;
        memmove(v, v + 1, 6 * sizeof(float));
        v[6] = p[j] * p[2 * D + j];
        p[j] = dot(v, w + 7 * j, 7) * p[D + j];
    }
    MV("shortconv.out_proj", p, out);
}
static void attention(int i, float *x, float *out) {
    bool lfm = M->arch == LFM, qwen = M->arch == QWEN, local = lfm && i % 4 == 0;
    int pos = M->pos, dim = qwen ? 256 : 128, rot = qwen ? 64 : 128,
        heads = M->arch == CPM ? 32 : 16, groups = lfm ? 4 : 2;
    int width = dim * groups, window = local ? 256 : M->opt.context;
    float q[8192], g[4096], a[4096];
    float *cache = M->layers[i].kv, *k = cache + 2 * width * (pos % window), *v = k + width;
    MV("attn_q", x, q);
    MV("attn_k", x, k);
    MV("attn_v", x, v);
    if (qwen) {
        for (int h = 0; h < heads; h++) {
            memmove(q + h * dim, q + 2 * h * dim, dim * 4);
            memcpy(g + h * dim, q + (2 * h + 1) * dim, dim * 4);
        }
    } else
        MV("attn_gate", x, g);
    float base = qwen ? 1e7f : !lfm ? 5e6f : local ? 1e4f : 1e6f;
    const float *factors = lfm && !local ? (const float *)tensor(-1, "rope_freqs.weight")->p : NULL;
    float c[64], s[64];
    for (int j = 0; j < rot / 2; j++) {
        float phase = pos * powf(base, -2.f * j / rot) / (factors ? factors[j] : 1);
        c[j] = cosf(phase);
        s[j] = sinf(phase);
    }
    for (int h = 0; h < heads + groups; h++) {
        float *z = h < heads ? q + h * dim : k + (h - heads) * dim;
        if (lfm || qwen)
            norm(z, z, h < heads ? W("attn_q_norm") : W("attn_k_norm"), dim);
        for (int j = 0; j < rot / 2; j++) {
            float u = z[j], b = z[j + rot / 2];
            z[j] = u * c[j] - b * s[j];
            z[j + rot / 2] = u * s[j] + b * c[j];
        }
    }
    int count = pos < window ? pos + 1 : window;
    int rows[2051], selected = qwen ? qwen_select(i, x, rows) : 0;
    if (selected)
        count = selected;
#pragma omp parallel for if (count > 32)
    for (int h = 0; h < heads; h++) {
        float scores[count], max = -INFINITY, total = 0;
        float *keys = cache + (h * groups / heads) * dim, *y = a + h * dim;
        for (int j = 0; j < count; j++) {
            scores[j] =
                dot(q + h * dim, keys + 2 * width * (selected ? rows[j] : j), dim) / sqrtf(dim);
            max = fmaxf(max, scores[j]);
        }
        memset(y, 0, dim * 4);
        for (int j = 0; j < count; j++) {
            float w = expf(scores[j] - max);
            total += w;
            for (int l = 0; l < dim; l++)
                y[l] += w * keys[width * (2 * (selected ? rows[j] : j) + 1) + l];
        }
        for (int l = 0; l < dim; l++)
            y[l] *= sigmoid(g[lfm ? h : h * dim + l]) / total;
    }
    MV("attn_output", a, out);
}
static void ffn(Tensor *gate, Tensor *up, Tensor *down, int expert, float *x, float *out) {
    float a[8192], b[8192];
    mat(gate, x, a, expert);
    mat(up, x, b, expert);
    for (int j = 0; j < gate->m; j++)
        a[j] = silu(a[j]) * b[j];
    mat(down, a, out, expert);
}
static void moe(int i, float *x, float *out) {
    bool cpm = M->arch == CPM;
    int n = cpm ? 160 : 256, used = cpm ? 16 : 8;
    float score[256], rank[256], sum = 0, expert[16][D];
    int selected[16];
    const float *bias = cpm ? (const float *)tensor(i, "exp_probs_b.bias")->p : NULL;
    MV("ffn_gate_inp", x, score);
    for (int j = 0; j < n; j++) {
        if (cpm)
            score[j] = sigmoid(score[j]);
        rank[j] = score[j] + (bias ? bias[j] : 0);
    }
    for (int j = 0; j < used; j++) {
        int best = 0;
        for (int l = 1; l < n; l++)
            if (rank[l] > rank[best])
                best = l;
        selected[j] = best;
        rank[best] = -INFINITY;
    }
    for (int j = used - 1; j >= 0; j--) {
        int l = selected[j];
        if (!cpm)
            score[l] = expf(score[l] - score[selected[0]]);
        sum += score[l];
    }
    Tensor *gate = T("ffn_gate_exps"), *up = T("ffn_up_exps"), *down = T("ffn_down_exps");
#pragma omp parallel for schedule(static)
    for (int j = 0; j < used; j++)
        ffn(gate, up, down, selected[j], x, expert[j]);
    ffn(T("ffn_gate_shexp"), T("ffn_up_shexp"), T("ffn_down_shexp"), 0, x, out);
    if (!cpm) {
        float w = sigmoid(dot(x, W("ffn_gate_inp_shexp"), D));
        for (int j = 0; j < D; j++)
            out[j] *= w;
    }
    for (int j = 0; j < used; j++) {
        float w = score[selected[j]] * (cpm ? 3.66f : 1.f) / sum;
        for (int k = 0; k < D; k++)
            out[k] += w * expert[j][k];
    }
}
static void dense_prompt(int i, float batch[][4 * D], int count) {
    int hidden = T("ffn_gate")->m;
    float input[count * D], gate[count * hidden], up[count * hidden];
    for (int t = 0; t < count; t++)
        norm(input + t * D, batch[t], W("ffn_norm"), D);
    batch_mat(T("ffn_gate"), input, gate, count);
    batch_mat(T("ffn_up"), input, up, count);
#pragma omp parallel for
    for (int j = 0; j < count * hidden; j++)
        gate[j] = silu(gate[j]) * up[j];
    batch_mat(T("ffn_down"), gate, input, count);
    for (int t = 0; t < count; t++) {
        float *y = input + t * D;
        if (M->arch == LFM)
            norm(y, y, W("post_ffw_norm"), D);
        for (int j = 0; j < D; j++)
            batch[t][j] += y[j];
    }
}
void forward(const int *ids, int count, bool logits, atomic_bool *cancel) {
    float batch[16][4 * D], y[D], z[D], inj[4];
    int base = M->pos;
    bool lfm = M->arch == LFM, qwen = M->arch == QWEN;
    Tensor *emb = tensor(-1, "token_embd.weight");
    for (int t = 0; t < count; t++) {
        float *x = batch[t];
        unpack(emb, ids[t], x);
        if (qwen)
            for (int j = 1; j < 4; j++)
                memcpy(x + j * D, x, D * 4);
    }
    for (int i = 0; i < (lfm ? 24 : qwen ? 40 : 28); i++) {
        bool dense = count > 1 && (lfm || (!qwen && !i));
        // Process the same layer across the prompt before advancing to the next.
        for (int t = 0; t < count; t++) {
            M->pos = base + t;
            float *x = batch[t];
            int id = ids[t];
            if (atomic_load(cancel))
                return;
            if (qwen && i == 1)
                qwen_ple(id, x);
            for (int part = 0; part < (dense ? 1 : 2); part++) {
                if (qwen)
                    qwen_mix(i, part, x, y, inj);
                else
                    norm(y, x, part ? W("ffn_norm") : W("attn_norm"), D);
                if (part) {
                    if (lfm || (!qwen && !i))
                        ffn(T("ffn_gate"), T("ffn_up"), T("ffn_down"), 0, y, z);
                    else
                        moe(i, y, z);
                } else if (lfm && (i == 0 || i % 2))
                    shortconv(i, y, z);
                else if (qwen && i % 4 != 3)
                    qwen_delta(i, y, z);
                else
                    attention(i, y, z);
                if (lfm)
                    norm(z, z, part ? W("post_ffw_norm") : W("post_attention_norm"), D);
                for (int h = 0; h < (qwen ? 4 : 1); h++) {
                    float w = qwen ? 2 * sigmoid(inj[h] * .25f) : 1;
                    for (int j = 0; j < D; j++)
                        x[h * D + j] += w * z[j];
                }
            }
        }
        if (dense)
            dense_prompt(i, batch, count);
    }
    M->pos = base + count;
    float *x = batch[count - 1];
    if (!logits)
        return;
    if (qwen)
        qwen_mix(-1, 0, x, y, NULL);
    else
        norm(y, x, (const float *)tensor(-1, "output_norm.weight")->p, D);
    mat(lfm ? emb : tensor(-1, "output.weight"), y, M->logits, 0);
}
