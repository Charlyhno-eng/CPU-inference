#include "../kernels/kv.h"
#include "network.h"
#include "ops.h"
#include "../model/tokenizer.h"

void norm(float *out, const float *x, const float *w, int n) {
    float a = 1.f / sqrtf(dot(x, x, n) / n + (M->arch == LFM ? 1e-5f : 1e-6f));
    for (int j = 0; j < n; j++)
        out[j] = a * x[j] * w[j];
}
static void shortconv(int i, float *x, float *out) {
    float p[3 * D];
    mat(LAYER(shortconv_in_proj), x, p, 0);
    float *history = M->layers[i].conv;
    const float *w = VEC(shortconv_conv);
    for (int j = 0; j < D; j++) {
        float *v = history + 7 * j;
        memmove(v, v + 1, 6 * sizeof(float));
        v[6] = p[j] * p[2 * D + j];
        p[j] = dot(v, w + 7 * j, 7) * p[D + j];
    }
    mat(LAYER(shortconv_out_proj), p, out, 0);
}
// The two projections are independent across tokens. Advance the seven-tap
// history in token order between them, including across prompt chunks.
static void shortconv_prompt(int i, float batch[][4 * D], int count) {
    float x[count * D], projected[count * 3 * D];
    for (int t = 0; t < count; t++)
        norm(x + t * D, batch[t], VEC(attn_norm), D);
    batch_mat(LAYER(shortconv_in_proj), x, projected, count);
    float *history = M->layers[i].conv;
    const float *w = VEC(shortconv_conv);
    for (int t = 0; t < count; t++) {
        float *p = projected + t * 3 * D;
        for (int j = 0; j < D; j++) {
            float *v = history + 7 * j;
            memmove(v, v + 1, 6 * sizeof(float));
            v[6] = p[j] * p[2 * D + j];
            x[t * D + j] = dot(v, w + 7 * j, 7) * p[D + j];
        }
    }
    batch_mat(LAYER(shortconv_out_proj), x, projected, count);
    for (int t = 0; t < count; t++) {
        float *y = projected + t * D;
        norm(y, y, VEC(post_attention_norm), D);
        for (int j = 0; j < D; j++)
            batch[t][j] += y[j];
    }
}
// Commit one key/value pair at a time, including across a sliding-window
// wrap. The projections on either side can run over the whole prompt.
static void attend(int i, float *x, float *q, float *g, float *a, float *k, const float *v) {
    bool lfm = M->arch == LFM, qwen = M->arch == QWEN, local = lfm && i % 4 == 0;
    int pos = M->pos, dim = qwen ? 256 : 128, rot = qwen ? 64 : 128,
        heads = M->arch == CPM ? 32 : 16, groups = lfm ? 4 : 2;
    int width = dim * groups, window = local ? 256 : M->opt.context;
    void *storage = M->layers[i].kv;
    if (qwen) {
        for (int h = 0; h < heads; h++) {
            memmove(q + h * dim, q + 2 * h * dim, dim * 4);
            memcpy(g + h * dim, q + (2 * h + 1) * dim, dim * 4);
        }
    }
    float base = qwen ? 1e7f : !lfm ? 5e6f : local ? 1e4f : 1e6f;
    const float *factors = lfm && !local ? (const float *)M->weights[0].rope_freqs->p : NULL;
    float c[64], s[64];
    for (int j = 0; j < rot / 2; j++) {
        float phase = pos * powf(base, -2.f * j / rot) / (factors ? factors[j] : 1);
        c[j] = cosf(phase);
        s[j] = sinf(phase);
    }
    const float *qn = lfm || qwen ? VEC(attn_q_norm) : NULL;
    const float *kn = lfm || qwen ? VEC(attn_k_norm) : NULL;
    for (int h = 0; h < heads + groups; h++) {
        float *z = h < heads ? q + h * dim : k + (h - heads) * dim;
        if (lfm || qwen)
            norm(z, z, h < heads ? qn : kn, dim);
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
    kv_store(storage, M->kv_fp16, pos % window, width, k, v);
    if (M->kv_fp16) {
#pragma omp parallel for schedule(static) if (count > 32)
        for (int h = 0; h < heads; h += 4) {
            const _Float16 *keys = (const _Float16 *)storage + (h * groups / heads) * dim;
            float *y = a + h * dim;
            kv_attention(keys, width, selected ? rows : NULL, count, q + h * dim, y, dim, 4);
            for (int r = 0; r < 4; r++)
                for (int d = 0; d < dim; d++)
                    y[r * dim + d] *= sigmoid(g[lfm ? h + r : (h + r) * dim + d]);
        }
        return;
    }
    float *cache = storage;
    // Two adjacent heads share a KV group. Traverse each cache row once
    // for the pair, retaining the original reduction order within each head.
    // LFM uses one gate per head. Keep its scalar gate rounding unchanged.
    if (!lfm && count >= 128) {
#pragma omp parallel for schedule(static)
        for (int h = 0; h < heads; h += 2) {
            float scores[2][count], peak[2] = {-INFINITY, -INFINITY}, total[2] = {0};
            const float *keys = cache + (h * groups / heads) * dim;
            for (int j = 0; j < count; ++j) {
                const float *key = keys + 2 * width * (selected ? rows[j] : j);
                for (int r = 0; r < 2; ++r) {
                    scores[r][j] = dot(q + (h + r) * dim, key, dim) / sqrtf(dim);
                    peak[r] = fmaxf(peak[r], scores[r][j]);
                }
            }
            float *y = a + h * dim;
            memset(y, 0, 2 * dim * sizeof(float));
            for (int j = 0; j < count; ++j) {
                const float *value = keys + width * (2 * (selected ? rows[j] : j) + 1);
                float u = expf(scores[0][j] - peak[0]), v = expf(scores[1][j] - peak[1]);
                total[0] += u;
                total[1] += v;
                for (int l = 0; l < dim; ++l) {
                    y[l] += u * value[l];
                    y[dim + l] += v * value[l];
                }
            }
            for (int r = 0; r < 2; ++r)
                for (int l = 0; l < dim; ++l)
                    y[r * dim + l] *= sigmoid(g[(h + r) * dim + l]) / total[r];
        }
        return;
    }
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
}

static void attention(int i, float *x, float *out) {
    float q[8192], g[4096], a[4096];
    int width = M->arch == CPM ? 256 : 512;
    float k[1024];
    Tensor *weights[] = {LAYER(attn_q), LAYER(attn_k), LAYER(attn_v),
                         M->arch == QWEN ? NULL : LAYER(attn_gate)};
    float *outputs[] = {q, k, k + width, g};
    grouped_projections(weights, outputs, x, M->arch == QWEN ? 3 : 4, 1);
    attend(i, x, q, g, a, k, k + width);
    mat(LAYER(attn_output), a, out, 0);
}

static void attention_prompt(int i, float batch[][4 * D], int count) {
    bool lfm = M->arch == LFM, qwen = M->arch == QWEN;
    int base = M->pos, width = M->arch == CPM ? 256 : 512;
    int dim = lfm ? D : 4096, nq = qwen ? 8192 : dim, ng = lfm ? 16 : 4096;
    float x[count * D], q[count * nq], gates[count * ng], a[count * dim];
    float keys[count * width], values[count * width], inj[16][4];
    for (int t = 0; t < count; t++) {
        if (qwen)
            qwen_mix(i, 0, batch[t], x + t * D, inj[t]);
        else
            norm(x + t * D, batch[t], VEC(attn_norm), D);
    }
    if (qwen && i % 4 != 3) {
        qwen_delta(i, x, x, count);
    } else {
        Tensor *weights[] = {LAYER(attn_q), LAYER(attn_k), LAYER(attn_v),
                             qwen ? NULL : LAYER(attn_gate)};
        float *outputs[] = {q, keys, values, gates};
        grouped_projections(weights, outputs, x, qwen ? 3 : 4, count);
        for (int t = 0; t < count; t++) {
            M->pos = base + t;
            attend(i, x + t * D, q + t * nq, gates + t * ng, a + t * dim,
                   keys + t * width, values + t * width);
        }
        batch_mat(LAYER(attn_output), a, x, count);
    }
    for (int t = 0; t < count; t++) {
        float *y = x + t * D;
        if (lfm)
            norm(y, y, VEC(post_attention_norm), D);
        for (int h = 0; h < (qwen ? 4 : 1); h++) {
            float w = qwen ? 2 * sigmoid(inj[t][h] * .25f) : 1;
            for (int j = 0; j < D; j++)
                batch[t][h * D + j] += w * y[j];
        }
    }
}
static void ffn(Tensor *gate, Tensor *up, Tensor *down, int expert, float *x, float *out, const PairInput *pair) {
    if (gate->m >= 7680 && dense_ffn(gate, up, down, x, out))
        return;
    float a[8192], b[8192];
    if (pair)
        prepared_pair(gate, up, x, a, b, expert, pair);
    else
        mat_pair(gate, up, x, a, b, expert);
    for (int j = 0; j < gate->m; j++)
        a[j] = silu(a[j]) * b[j];
    mat(down, a, out, expert);
}
static void route(int i, float *x, int *selected, float *weights) {
    bool cpm = M->arch == CPM;
    int n = cpm ? 160 : 256, used = cpm ? 16 : 8;
    float score[256], rank[256], sum = 0;
    const float *bias = cpm ? (const float *)LAYER(exp_probs_b_bias)->p : NULL;
    mat(LAYER(ffn_gate_inp), x, score, 0);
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
    for (int j = 0; j < used; j++)
        weights[j] = score[selected[j]] * (cpm ? 3.66f : 1.f) / sum;
}

static void shared_expert(int i, float *x, float *out) {
    ffn(LAYER(ffn_gate_shexp), LAYER(ffn_up_shexp), LAYER(ffn_down_shexp), 0, x, out, NULL);
    if (M->arch == QWEN) {
        float w = sigmoid(dot(x, VEC(ffn_gate_inp_shexp), D));
        for (int j = 0; j < D; j++)
            out[j] *= w;
    }
}

static void moe(int i, float *x, float *out) {
    int selected[16], used = M->arch == CPM ? 16 : 8;
    float weights[16], expert[16][D];
    route(i, x, selected, weights);
    Tensor *gate = LAYER(ffn_gate_exps), *up = LAYER(ffn_up_exps), *down = LAYER(ffn_down_exps);
    // Observe decode only. Admit at most one frequently selected expert
    // per layer every 32 steps, never copy the full pool of experts.
    if (M->cache_experts) {
        Layer *layer = &M->layers[i];
        for (int j = 0; j < used; ++j)
            layer->visits[selected[j]]++;
        if (++layer->calls == 32) {
            int best = 0;
            for (int e = 1; e < gate->z; ++e)
                if (layer->visits[e] > layer->visits[best]) best = e;
            // Packing reads and rewrites three matrices. Require sustained
            // demand and avoid replacing a similarly popular resident.
            int hits = layer->visits[best];
            int resident = gate->packed ? layer->visits[gate->packed_expert] : 0;
            if (hits >= 24 && hits >= resident + 4) {
                pack_projection(gate, best);
                pack_projection(up, best);
                pack_projection(down, best);
            }
            memset(layer->visits, 0, sizeof layer->visits);
            layer->calls = 0;
        }
    }
    PairInput pair;
    prepare_pair(gate, up, x, &pair);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < used; j++)
        ffn(gate, up, down, selected[j], x, expert[j], &pair);
    shared_expert(i, x, out);
    for (int j = 0; j < used; j++)
        for (int k = 0; k < D; k++)
            out[k] += weights[j] * expert[j][k];
}

// Group prompt positions choosing the same expert. Keep each result in
// its original slot so weighted sums retain the single-token ordering.
static void moe_prompt(int i, float batch[][4 * D], int count, float *results) {
    bool qwen = M->arch == QWEN;
    int used = qwen ? 8 : 16, n = qwen ? 256 : 160;
    int slots[256][16], lengths[256] = {0};
    float x[16][D], weights[16][16], inj[16][4];
    for (int t = 0; t < count; t++) {
        if (qwen)
            qwen_mix(i, 1, batch[t], x[t], inj[t]);
        else
            norm(x[t], batch[t], VEC(ffn_norm), D);
        int selected[16];
        route(i, x[t], selected, weights[t]);
        for (int j = 0; j < used; j++) {
            int e = selected[j];
            slots[e][lengths[e]++] = t * used + j;
        }
    }
    Tensor *gate = LAYER(ffn_gate_exps), *up = LAYER(ffn_up_exps), *down = LAYER(ffn_down_exps);
#pragma omp parallel for schedule(dynamic, 1)
    for (int e = 0; e < n; e++) {
        int len = lengths[e];
        if (!len)
            continue;
        if (len == 1) {
            int slot = slots[e][0];
            ffn(gate, up, down, e, x[slot / used], results + slot * D, NULL);
            continue;
        }
        float input[16 * D], a[16 * 512], b[16 * 512];
        for (int j = 0; j < len; j++)
            memcpy(input + j * D, x[slots[e][j] / used], D * sizeof(float));
        expert_mat(gate, input, a, len, e);
        expert_mat(up, input, b, len, e);
        for (int j = 0; j < len * 512; j++)
            a[j] = silu(a[j]) * b[j];
        expert_mat(down, a, input, len, e);
        for (int j = 0; j < len; j++)
            memcpy(results + slots[e][j] * D, input + j * D, D * sizeof(float));
    }
    for (int t = 0; t < count; t++) {
        float out[D];
        shared_expert(i, x[t], out);
        for (int j = 0; j < used; j++)
            for (int k = 0; k < D; k++)
                out[k] += weights[t][j] * results[(t * used + j) * D + k];
        for (int h = 0; h < (qwen ? 4 : 1); h++) {
            float w = qwen ? 2 * sigmoid(inj[t][h] * .25f) : 1;
            for (int k = 0; k < D; k++)
                batch[t][h * D + k] += w * out[k];
        }
    }
}
static void dense_prompt(int i, float batch[][4 * D], int count) {
    int hidden = LAYER(ffn_gate)->m;
    float input[count * D], gate[count * hidden], up[count * hidden];
    for (int t = 0; t < count; t++)
        norm(input + t * D, batch[t], VEC(ffn_norm), D);
    Tensor *weights[] = {LAYER(ffn_gate), LAYER(ffn_up)};
    float *outputs[] = {gate, up};
    grouped_projections(weights, outputs, input, 2, count);
#pragma omp parallel for schedule(static, 256)
    for (int j = 0; j < count * hidden; j++)
        gate[j] = silu(gate[j]) * up[j];
    batch_mat(LAYER(ffn_down), gate, input, count);
    for (int t = 0; t < count; t++) {
        float *y = input + t * D;
        if (M->arch == LFM)
            norm(y, y, VEC(post_ffw_norm), D);
        for (int j = 0; j < D; j++)
            batch[t][j] += y[j];
    }
}
void forward(const int *ids, int count, bool logits, atomic_bool *cancel) {
    if (M->arch == DORY) { dory_forward(ids, count, logits, cancel); return; }
    float batch[16][4 * D], y[D], z[D], inj[4];
    int base = M->pos;
    bool lfm = M->arch == LFM, qwen = M->arch == QWEN;
    Tensor *emb = M->weights[0].token_embd;
    for (int t = 0; t < count; t++) {
        float *x = batch[t];
        unpack(emb, ids[t], x);
        if (qwen)
            for (int j = 1; j < 4; j++)
                memcpy(x + j * D, x, D * 4);
    }
    int layers = lfm ? 24 : qwen ? 40 : 28;
    for (int i = 0; i < layers; i++) {
        M->pos = base;
        if (atomic_load(cancel))
            return;
        if (qwen && i == 1)
            for (int t = 0; t < count; t++) {
                M->pos = base + t;
                qwen_ple(ids[t], batch[t]);
            }
        M->pos = base;
        if (count > 1) {
            if (lfm && (i == 0 || i % 2))
                shortconv_prompt(i, batch, count);
            else
                attention_prompt(i, batch, count);
            // The final layer has committed its history. Its feed-forward
            // output is only consumed when this batch needs logits.
            if (!logits && i == layers - 1)
                break;
            if (lfm || (!qwen && !i))
                dense_prompt(i, batch, count);
            else
                moe_prompt(i, batch, count, M->expert_results);
            continue;
        }
        float *x = batch[0];
        for (int part = 0; part < 2; part++) {
            if (qwen)
                qwen_mix(i, part, x, y, inj);
            else
                norm(y, x, part ? VEC(ffn_norm) : VEC(attn_norm), D);
            if (part) {
                if (lfm || (!qwen && !i))
                    ffn(LAYER(ffn_gate), LAYER(ffn_up), LAYER(ffn_down), 0, y, z, NULL);
                else
                    moe(i, y, z);
            } else if (lfm && (i == 0 || i % 2))
                shortconv(i, y, z);
            else if (qwen && i % 4 != 3)
                qwen_delta(i, y, z, 1);
            else
                attention(i, y, z);
            if (lfm)
                norm(z, z, part ? VEC(post_ffw_norm) : VEC(post_attention_norm), D);
            for (int h = 0; h < (qwen ? 4 : 1); h++) {
                float w = qwen ? 2 * sigmoid(inj[h] * .25f) : 1;
                for (int j = 0; j < D; j++)
                    x[h * D + j] += w * z[j];
            }
        }
    }
    M->pos = base + count;
    float *x = batch[count - 1];
    if (!logits)
        return;
    if (qwen)
        qwen_mix(-1, 0, x, y, NULL);
    else
        norm(y, x, (const float *)M->weights[0].output_norm->p, D);
    Tensor *vocab = lfm ? emb : M->weights[0].output;
    if (M->allowed_count)
        selected_rows(vocab, y, M->logits, M->allowed, M->allowed_count);
    else
        mat(vocab, y, M->logits, 0);
}
