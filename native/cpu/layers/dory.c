#include "../kernels/kv.h"
#include "../kernels/quant.h"
#include "../model/model.h"
#include "network.h"
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

// NVIDIA Nemotron Labs Dory2.0 4B. Each pass owns its cache and
// conditioning vectors, while the recurrent projections share weights.
enum {
    H = 3072,
    C = 256,
    MIX = 11264,
    B = 16,
    IN = 14,
    REC = 24,
    PASSES = 4,
    OUT = 14,
    LAST = IN + REC * PASSES,
    TOTAL = LAST + OUT
};
_Static_assert((int)TOTAL <= MAX_LAYERS, "Dory cache capacity");
void dory_reset(void) {
    for (int l = 0; l < TOTAL; l++) {
        Layer *a = M->layers + l;
        if (a->state)
            memset(a->state, 0, H * 64 * sizeof(float));
        if (a->conv)
            memset(a->conv, 0, MIX * 3 * sizeof(float));
    }
}
static const char pattern[] = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
static int physical(int l) {
    return l < IN ? l : l < LAST ? IN + (l - IN) % REC : l - LAST + IN + REC;
}
static float sigmoid(float x) { return 1 / (1 + expf(fminf(80, -x))); }
static float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }
static void rms(float *y, const float *x, const float *w, int n) {
    float a = 1 / sqrtf(dot(x, x, n) / n + 1e-5f);
    for (int j = 0; j < n; j++)
        y[j] = a * x[j] * (w ? w[j] : 1);
}
static Tensor *checked(Tensor *t, int n, int rows, int type) {
    REQUIRE(t->n == n && t->m == rows && t->type == type && t->z == 1);
    return t;
}
#define WEIGHT(name, n, m) checked(T(name), n, m, 30)
#define VECTOR(name, n) checked(T(name), n, 1, 0)
#define BIAS(name, n) ((const float *)checked(tensor(i, name ".bias"), n, 1, 0)->p)

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Symmetric groups of 64. Store weights offset by 128 for unsigned
// times signed VNNI and subtract the matching activation sum.
typedef struct {
    // One cache line of scales followed by sixteen aligned VNNI loads.
    float scale[16];
    Byte values[16][64];
} Packed;
typedef struct {
    float scale;
    int correction;
    int8_t values[64];
} Activation;
static float factor(const float *x) {
    float peak = 0;
#pragma omp simd reduction(max : peak)
    for (int j = 0; j < 64; j++)
        peak = fmaxf(peak, fabsf(x[j]));
    return peak / 127;
}
static void pack_model(atomic_bool *cancel) {
    const char *mode = getenv("CPU_DORY_BF16");
    if (mode && !strcmp(mode, "1"))
        return;
    size_t page = sysconf(_SC_PAGESIZE);
    for (int i = 0; i < M->nt; i++) {
        REQUIRE(!atomic_load(cancel));
        Tensor *t = M->tensors + i;
        if (t->type != 30 || !strcmp(t->name, "token_embd.weight") || t->n < H)
            continue;
        int groups = t->n / 64;
        REQUIRE(groups % 16 == 0);
        size_t bytes = (size_t)t->m * (groups / 16) * sizeof(Packed);
        Packed *p = aligned_alloc(page, (bytes + page - 1) & ~(page - 1));
        if (p && bytes >= 2 * 1024 * 1024)
            madvise(p, bytes, MADV_HUGEPAGE);
        REQUIRE(p);
        t->packed = p;
#pragma omp parallel for schedule(static)
        for (int r = 0; r < t->m; r++) {
            float row[12288];
            unpack(t, r, row);
            for (int g = 0; g < groups; g++) {
                float *x = row + 64 * g;
                Packed *w = p + (r * groups + g) / 16;
                w->scale[g % 16] = factor(x);
                float inv = w->scale[g % 16] ? 1 / w->scale[g % 16] : 0;
                for (int j = 0; j < 64; j++)
                    w->values[g % 16][j] = 128 + (int)nearbyintf(x[j] * inv);
            }
        }
        // Release the mapped BF16 pages once this projection has a packed copy.
        uintptr_t start = ((uintptr_t)t->p + page - 1) & ~(page - 1);
        uintptr_t end = ((uintptr_t)t->p + (size_t)t->stride * t->m) & ~(page - 1);
        if (end > start)
            madvise((void *)start, end - start, MADV_DONTNEED);
    }
}
static inline __attribute__((always_inline)) void
packed_row(const Packed *w, const Activation *act, int groups, float *y, int stride, int count) {
    __m512 acc[B];
    for (int b = 0; b < count; b++)
        acc[b] = _mm512_setzero_ps();
    for (int g = 0; g < groups; g++) {
        const Packed *tile = w + g / 16;
        __m512i u = _mm512_load_si512(tile->values[g % 16]);
        for (int b = 0; b < count; b++) {
            const Activation *a = &act[g * count + b];
            __m512i offset = _mm512_zextsi128_si512(_mm_cvtsi32_si128(a->correction));
            __m512i s = _mm512_dpbusd_epi32(offset, u, _mm512_loadu_si512(a->values));
            acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s),
                                     _mm512_set1_ps(a->scale * tile->scale[g % 16]), acc[b]);
        }
    }
    for (int b = 0; b < count; b++)
        y[b * stride] = _mm512_reduce_add_ps(acc[b]);
}
static void packed_project(Tensor *t, const float *x, float *y, int count) {
    int groups = t->n / 64;
    Activation act[count * groups];
    for (int b = 0; b < count; b++) {
        for (int g = 0; g < groups; g++, x += 64) {
            Activation *a = &act[g * count + b];
            a->scale = factor(x);
            float inv = a->scale ? 1 / a->scale : 0;
            int sum = 0;
#pragma omp simd reduction(+ : sum)
            for (int j = 0; j < 64; j++) {
                int v = (int)nearbyintf(x[j] * inv);
                a->values[j] = v;
                sum += v;
            }
            // Seed lane zero with the zero-point correction. This keeps
            // the integer result and the subsequent FP32 reduction identical.
            a->correction = -128 * sum;
        }
    }
#pragma omp parallel for schedule(static)
    for (int r = 0; r < t->m; r++) {
        const Packed *w = (const Packed *)t->packed + r * (groups / 16);
        // Specialize the two common widths so the compiler can keep
        // the accumulators in registers throughout the projection.
        if (count == 1)
            packed_row(w, act, groups, y + r, t->m, 1);
        else if (count == B)
            packed_row(w, act, groups, y + r, t->m, B);
        else
            packed_row(w, act, groups, y + r, t->m, count);
    }
}
#endif

// Expand BF16 directly in registers. Reuse each weight vector across
// prompt rows, with FP32 accumulators for both prefill and decode.
static void project(Tensor *t, const float *x, float *y, int count) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (t->packed) {
        packed_project(t, x, y, count);
        return;
    }
#endif
    int n = t->n, m = t->m;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < m; r++) {
        const Byte *p = t->p + (size_t)r * t->stride;
#ifdef __AVX512BW__
        __m512 sum[B];
        for (int b = 0; b < count; b++)
            sum[b] = _mm512_setzero_ps();
        for (int j = 0; j < n; j += 16) {
            __m256i u = _mm256_loadu_si256((const __m256i *)(p + 2 * j));
            __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u), 16));
            for (int b = 0; b < count; b++)
                sum[b] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x + b * n + j), sum[b]);
        }
        for (int b = 0; b < count; b++)
            y[b * m + r] = _mm512_reduce_add_ps(sum[b]);
#else
        (void)p;
        float row[12288];
        unpack(t, r, row);
        for (int b = 0; b < count; b++)
            y[b * m + r] = dot(row, x + b * n, n);
#endif
    }
}
static void linear(Tensor *t, const float *bias, const float *x, float *y) {
    project(t, x, y, 1);
    for (int j = 0; j < t->m; j++)
        y[j] += bias[j];
}
#define LINEAR(name, n, m, x, y) linear(WEIGHT(name, n, m), BIAS(name, m), x, y)
typedef struct {
    float gamma[H], beta[H], gate[H], adapter[C];
} Condition;
typedef struct {
    float gamma[H], beta[H], mix[H], exit[H];
} EntryGate;
static EntryGate entries[PASSES];

void dory_init(atomic_bool *cancel) {
    int i = -1;
    REQUIRE(M->nv == 131072);
    WEIGHT("token_embd", H, M->nv);
    WEIGHT("output", H, M->nv);
    VECTOR("output_norm", H);
    VECTOR("loop_entry_norm", H);
    VECTOR("state_alpha", H);
    WEIGHT("state_update", H, H);
    (void)BIAS("state_update", H);
    float cond[PASSES][C];
    for (int k = 0; k < PASSES; k++) {
        float x[2 * C], tmp[C];
        for (int j = 0; j < C / 2; j++) {
            float freq = 100 * expf(-logf(100) * j / (C / 2));
            float a = freq * (k + 1) / PASSES;
            x[j] = cosf(a);
            x[j + C / 2] = sinf(a);
            x[j + C] = cosf(freq);
            x[j + C + C / 2] = sinf(freq);
        }
        LINEAR("loop_cond_up", 2 * C, C, x, tmp);
        for (int j = 0; j < C; j++)
            tmp[j] *= sigmoid(tmp[j]);
        LINEAR("loop_cond_down", C, C, tmp, cond[k]);
        EntryGate *e = entries + k;
        LINEAR("loop_entry_gamma", C, H, cond[k], e->gamma);
        LINEAR("loop_entry_beta", C, H, cond[k], e->beta);
        LINEAR("loop_input_mix", C, H, cond[k], e->mix);
        LINEAR("loop_exit_gate", C, H, cond[k], e->exit);
    }
    for (int l = 0; l < TOTAL; l++) {
        i = physical(l);
        Layer *a = M->layers + l;
        VECTOR("attn_norm", H);
        if (l >= IN) {
            Condition *c = calloc(1, sizeof *c);
            REQUIRE(c);
            a->pool = (float *)c;
            float *x = cond[l >= LAST ? PASSES - 1 : (l - IN) / REC];
            LINEAR("loop_gamma", C, H, x, c->gamma);
            LINEAR("loop_beta", C, H, x, c->beta);
            LINEAR("loop_gate", C, H, x, c->gate);
            LINEAR("loop_adapter_gate", C, C, x, c->adapter);
            WEIGHT("loop_adapter_down", H, C);
            WEIGHT("loop_adapter_up", C, H);
        }
        if (pattern[i] == '-') {
            WEIGHT("ffn_up", H, 12288);
            WEIGHT("ffn_down", 12288, H);
        } else if (pattern[i] == '*') {
            WEIGHT("attn_q", H, H);
            WEIGHT("attn_k", H, 1024);
            WEIGHT("attn_v", H, 1024);
            WEIGHT("attn_output", H, H);
            a->kv = calloc((size_t)M->opt.context * 2048,
                           M->kv_fp16 ? sizeof(_Float16) : sizeof(float));
            REQUIRE(a->kv);
        } else {
            WEIGHT("attn_q", H, 512);
            WEIGHT("attn_k", H, 1536);
            WEIGHT("attn_v", H, 9216);
            WEIGHT("attn_gate", H, H);
            WEIGHT("ssm_alpha", H, 96);
            WEIGHT("ssm_beta", H, 288);
            checked(tensor(i, "ssm_a"), 96, 1, 0);
            (void)BIAS("ssm_dt", 96);
            checked(T("ssm_conv1d"), 4, MIX, 0);
            VECTOR("ssm_norm", H);
            WEIGHT("ssm_out", H, H);
            a->state = calloc(H * 64, sizeof(float));
            a->conv = calloc(MIX * 3, sizeof(float));
            REQUIRE(a->state && a->conv);
        }
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    pack_model(cancel);
#else
    (void)cancel;
#endif
}
static void attention(int i, Layer *a, float *x, float *y, int n) {
    float q[B * H], out[B * H];
    float k[B * 1024], v[B * 1024];
    project(T("attn_q"), x, q, n);
    project(T("attn_k"), x, k, n);
    project(T("attn_v"), x, v, n);
    for (int t = 0; t < n; t++)
        kv_store(a->kv, M->kv_fp16, M->pos + t, 1024, k + t * 1024, v + t * 1024);
    if (M->kv_fp16) {
#pragma omp parallel for
        for (int h = 0; h < 24 * n; h += 3) {
            const _Float16 *keys = (const _Float16 *)a->kv + h % 24 / 3 * 128;
            kv_attention(keys, 1024, NULL, M->pos + h / 24 + 1, q + h * 128, out + h * 128, 128, 3);
        }
        project(T("attn_output"), out, y, n);
        return;
    }
    const float *cache = a->kv;
#pragma omp parallel for
    for (int h = 0; h < 24 * n; h++) {
        int len = M->pos + h / 24 + 1, off = h % 24 / 3 * 128;
        float scores[32768], max = -INFINITY, total = 0;
        for (int j = 0; j < len; j++) {
            scores[j] = dot(q + h * 128, cache + off + j * 2048, 128) / sqrtf(128);
            max = fmaxf(max, scores[j]);
        }
        float *o = out + h * 128;
        memset(o, 0, 128 * sizeof(float));
        for (int j = 0; j < len; j++) {
            float s = expf(scores[j] - max);
            total += s;
            for (int d = 0; d < 128; d++)
                o[d] += s * cache[off + j * 2048 + 1024 + d];
        }
        for (int d = 0; d < 128; d++)
            o[d] /= total;
    }
    project(T("attn_output"), out, y, n);
}

static void gdp(int i, Layer *a, float *x, float *y, int n) {
    float v[B * 9216], k[B * 1536], q[B * 512], gate[B * H], alpha[B * 96], beta[B * 288],
        out[B * H];
    project(T("attn_v"), x, v, n);
    project(T("attn_k"), x, k, n);
    project(T("attn_q"), x, q, n);
    project(T("attn_gate"), x, gate, n);
    project(T("ssm_alpha"), x, alpha, n);
    project(T("ssm_beta"), x, beta, n);
    const float *w = W("ssm_conv1d"), *dt = BIAS("ssm_dt", 96),
                *decay = (const float *)tensor(i, "ssm_a")->p;
    const float *scale = W("ssm_norm");
    for (int b = 0; b < n; b++) {
        float mix[MIX];
        memcpy(mix, v + b * 9216, 9216 * sizeof(float));
        memcpy(mix + 9216, k + b * 1536, 1536 * sizeof(float));
        memcpy(mix + 10752, q + b * 512, 512 * sizeof(float));
        for (int j = 0; j < MIX; j++) {
            float *c = a->conv + 3 * j;
            float u =
                c[0] * w[4 * j] + c[1] * w[4 * j + 1] + c[2] * w[4 * j + 2] + mix[j] * w[4 * j + 3];
            c[0] = c[1];
            c[1] = c[2];
            c[2] = mix[j];
            mix[j] = u * sigmoid(u);
        }
        for (int j = 9216; j < MIX; j += 64) {
            float inv = 1 / sqrtf(dot(mix + j, mix + j, 64) + 1e-6f);
            for (int d = 0; d < 64; d++)
                mix[j + d] *= inv;
        }
        // Three rank-one updates per head. Apply decay only once and
        // read the resulting state with the final query.
#pragma omp parallel for
        for (int h = 0; h < 96; h++) {
            float g = expf(decay[h] * softplus(alpha[96 * b + h] + dt[h]));
            for (int step = 0; step < 3; step++) {
                float rate = sigmoid(beta[b * 288 + 96 * step + h]);
                float *key = mix + 9216 + step * 512 + h / 12 * 64;
                for (int d = h * 32; d < h * 32 + 32; d++) {
                    float *s = a->state + d * 64;
                    float delta = (mix[step * H + d] - g * dot(s, key, 64)) * rate;
                    for (int j = 0; j < 64; j++)
                        s[j] = s[j] * g + key[j] * delta;
                    if (step == 2) {
                        float z = gate[b * H + d];
                        out[b * H + d] =
                            dot(s, mix + 10752 + h / 12 * 64, 64) * 0.125f * z * sigmoid(z);
                    }
                }
                g = 1;
            }
        }
        for (int d = 0; d < H; d += 384) {
            float *p = out + b * H + d;
            rms(p, p, scale + d, 384);
        }
    }
    project(T("ssm_out"), out, y, n);
}

static void block(int l, float *x, int n) {
    int i = physical(l);
    Layer *a = M->layers + l;
    Condition *c = (Condition *)a->pool;
    float u[B * H], y[B * H], hidden[B * 12288];
    for (int b = 0; b < n; b++)
        rms(u + b * H, x + b * H, W("attn_norm"), H);
    if (c) {
        for (int j = 0; j < n * H; j++)
            u[j] = u[j] * (1 + c->gamma[j % H]) + c->beta[j % H];
        project(T("loop_adapter_down"), u, hidden, n);
        for (int j = 0; j < n * C; j++)
            hidden[j] *= c->adapter[j % C];
        project(T("loop_adapter_up"), hidden, y, n);
        for (int j = 0; j < n * H; j++)
            u[j] += y[j];
    }
    if (pattern[i] == '-') {
        project(T("ffn_up"), u, hidden, n);
        for (int j = 0; j < n * 12288; j++) {
            float z = fmaxf(hidden[j], 0);
            hidden[j] = z * z;
        }
        project(T("ffn_down"), hidden, y, n);
    } else if (pattern[i] == '*')
        attention(i, a, u, y, n);
    else
        gdp(i, a, u, y, n);
    for (int j = 0; j < n * H; j++)
        x[j] += y[j] * (c ? 1 + c->gate[j % H] : 1);
}

void dory_forward(const int *ids, int n, bool logits, atomic_bool *cancel) {
    int i = -1;
    float input[B * H], x[B * H], state[B * H], sum[B * H], update[B * H];
    REQUIRE(n <= B && n + M->pos <= M->opt.context);
    for (int b = 0; b < n; b++)
        unpack(T("token_embd"), ids[b], input + b * H);
    for (int l = 0; l < IN; l++) {
        if (atomic_load(cancel))
            return;
        block(l, input, n);
    }
    memcpy(state, input, n * H * sizeof(float));
    const float *alpha = W("state_alpha"), *bias = BIAS("state_update", H);
    for (int k = 0; k < PASSES; k++) {
        EntryGate *e = entries + k;
        for (int j = 0; j < n * H; j++)
            sum[j] = state[j] + input[j];
        if (!k)
            memcpy(x, sum, n * H * sizeof(float));
        else {
            for (int b = 0; b < n; b++)
                rms(x + b * H, sum + b * H, W("loop_entry_norm"), H);
            for (int j = 0; j < n * H; j++)
                x[j] = x[j] * (1 + e->gamma[j % H]) + e->beta[j % H] + input[j] * e->mix[j % H];
        }
        for (int l = 0; l < REC; l++) {
            if (atomic_load(cancel))
                return;
            block(IN + k * REC + l, x, n);
        }
        project(T("state_update"), sum, update, n);
        for (int j = 0; j < n * H; j++) {
            int d = j % H;
            state[j] += (x[j] - state[j]) * softplus(alpha[d]) * sigmoid(update[j] + bias[d]) *
                        (e->exit[d] + (k == 0));
        }
    }
    for (int l = LAST; l < TOTAL; l++) {
        if (atomic_load(cancel))
            return;
        block(l, state, n);
    }
    M->pos += n;
    if (logits) {
        rms(x, state + (n - 1) * H, W("output_norm"), H);
        project(T("output"), x, M->logits, 1);
    }
}
