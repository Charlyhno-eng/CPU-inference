#include "sampler.h"
#include "../kernels/quant.h"
#include "../model/model.h"
#include "../model/tokenizer.h"
#include "../layers/network.h"

#include <sys/mman.h>
#include <time.h>
Model *model;
void mini_engine_close(Model *m) {
    for (int j = 0; j < m->nt; j++) {
        free(m->tensors[j].packed);
    }
    for (int i = 0; i < 2; i++)
        if (m->map[i])
            munmap(m->map[i], m->size[i]);
    for (int j = 0; j < MAX_LAYERS; j++) {
        free(m->layers[j].kv);
        free(m->layers[j].pool);
        free(m->layers[j].state);
        free(m->layers[j].conv);
    }
    free(m->piece);
    free(m->vocab);
    free(m->merges);
    free(m->prefix_state);
    free(m->expert_results);
    free(m->ple);
    free(m->allowed);
    free(m->logits);
    free(m);
    M = NULL;
}
static size_t conv_floats(const Model *m) {
    return m->arch == LFM ? 7 * D : 4 * 8192;
}

// A fresh chat may reuse the fixed system prefix. Full attention and
// complete Qwen index blocks are append-only. Save just the recurrent
// state and local attention rows that later tokens can overwrite.
static size_t prefix_state(Model *m, int length, float *snapshot, bool restore) {
    size_t size = 0;
    for (int i = 0; i < MAX_LAYERS; i++) {
        Layer *l = m->layers + i;
        void *parts[] = {l->conv, l->state, i == 0 ? m->ple : NULL,
                          m->arch == LFM && i % 4 == 0 ? l->kv : NULL};
        // Snapshot offsets are in float-sized units, including packed KV rows.
        size_t counts[] = {conv_floats(m), 32 * 128 * 128, 10 * 4 * D,
                           (size_t)length * (m->kv_fp16 ? 512 : 1024)};
        for (int j = 0; j < 4; j++) {
            if (!parts[j])
                continue;
            if (snapshot) {
                if (restore)
                    memcpy(parts[j], snapshot + size, counts[j] * sizeof(float));
                else
                    memcpy(snapshot + size, parts[j], counts[j] * sizeof(float));
            }
            size += counts[j];
        }
    }
    return size;
}

void mini_engine_reset(Model *m) {
    m->prev[0] = m->prev[1] = 248044;
    m->pending = -1;
    m->recent_count = m->cursor = 0;
    m->pos = m->prepared = 0;
    if (m->arch == DORY) {
        dory_reset();
        return;
    }
    if (m->prefix_len) {
        prefix_state(m, m->prefix_len, m->prefix_state, true);
        memcpy(m->prev, m->prefix_prev, sizeof m->prev);
        m->pos = m->prepared = m->prefix_len;
        return;
    }
    if (m->ple)
        memset(m->ple, 0, 10 * 4 * D * sizeof(float));
    for (int j = 0; j < MAX_LAYERS; j++) {
        Layer *l = m->layers + j;
        if (l->state)
            memset(l->state, 0, 32 * 128 * 128 * sizeof(float));
        if (l->conv)
            memset(l->conv, 0, conv_floats(m) * sizeof(float));
    }
}
static int prompt(const char *text, int *ids, bool fresh);

Model *mini_engine_open(const MiniOptions *opt, atomic_bool *cancel, const char **err) {
    *err = "Unsupported, incomplete or unreadable GGUF";
    M = calloc(1, sizeof(Model));
    if (!M)
        return NULL;
    if (setjmp(M->fail)) {
        mini_engine_close(M);
        return NULL;
    }
    M->opt = *opt;
    if (M->opt.seed == UINT32_MAX)
        M->opt.seed = (uint32_t)time(NULL);
    load_model(opt->model_path, 0);
    bool q = M->arch == QWEN, l = M->arch == LFM;
    if (q) {
        char path[4096];
        snprintf(path, sizeof path, "%s", opt->model_path);
        char *s = strstr(path, "-00001-of-00002.");
        REQUIRE(s);
        s[5] = '2';
        load_model(path, 1);
        for (int j = 0; j < 16; j++)
            REQUIRE(M->mod[j] && M->offset[j] < 160003584 && M->mod[j] <= 160003584 - M->offset[j]);
        M->ple = calloc(10 * 4 * D, 4);
        REQUIRE(M->ple);
    }
    REQUIRE(M->vocab && M->merges && M->arch &&
            M->nt == (M->arch == DORY ? 774
                      : q             ? 912
                      : l             ? 287
                                      : 418));
    REQUIRE(M->nv == tensor(-1, "token_embd.weight")->m);
    if (M->arch != DORY)
        validate_layout();
    M->logits = calloc(M->nv, 4);
    REQUIRE(M->logits);
    if (!M->opt.context)
        M->opt.context = q ? 16384 : 32000;
    REQUIRE(M->opt.context >= 128 && M->opt.context <= 32768);
    const char *kv = getenv("CPU_KV_FP16");
    M->kv_fp16 = !kv || strcmp(kv, "0");
    for (int i = 0; i < (M->arch == DORY ? 0 : q ? 40 : l ? 24 : 28); i++) {
        Layer *a = M->layers + i;
        if (q ? i % 4 != 3 : l && (i == 0 || i % 2)) {
            a->conv = calloc(conv_floats(M), sizeof(float));
            REQUIRE(a->conv);
            if (q) {
                a->state = calloc(32 * 128 * 128, 4);
                REQUIRE(a->state);
            }
        } else {
            a->kv = calloc((size_t)(l && i % 4 == 0 ? 256 : M->opt.context) *
                               (M->arch == CPM ? 512 : 1024),
                           M->kv_fp16 ? sizeof(_Float16) : sizeof(float));
            REQUIRE(a->kv);
            if (q) {
                a->pool = calloc(((M->opt.context + 3) / 4) * 128, 4);
                REQUIRE(a->pool);
            }
        }
    }
    REQUIRE(!atomic_load(cancel));
    if (M->arch == CPM || q) {
        M->expert_results = malloc(16 * (q ? 8 : 16) * D * sizeof(float));
        REQUIRE(M->expert_results);
    }
    // With core binding each place represents one available physical core.
    // Avoid oversubscription when the process has a restricted CPU set.
    int available = omp_get_num_procs();
#if _OPENMP >= 201511
    int places = omp_get_num_places();
    if (places > 0 && places < available)
        available = places;
#endif
    M->opt.threads = opt->threads ? opt->threads : (available < 4 ? available : 4);
    M->prompt_threads = M->opt.threads;
    // Dense LFM saturates memory bandwidth with three decode workers.
    // Prompt batches still benefit from a fourth core.
    if (!opt->threads && l && M->opt.threads == 4)
        M->opt.threads = 3;
    omp_set_num_threads(M->prompt_threads);
    if (M->arch == DORY)
        dory_init(cancel);
    else {
        const char *tiles = getenv("CPU_TILES");
        bool all = tiles && !strcmp(tiles, "all");
        bool dense = tiles && !strcmp(tiles, "1");
        // On this CPU the extra dense copy costs more bandwidth than it
        // saves at full model size. Keep it available for explicit trials.
        if (all || (dense && l)) {
            for (int j = 0; j < M->nt && !atomic_load(cancel); ++j) {
                Tensor *t = M->tensors + j;
                if (t->z == 1 && ((l && (t->type == 12 || all)) ||
                                  (all && !strcmp(t->name, "output.weight"))))
                    pack_projection(t, 0);
            }
        }
        M->cache_experts = (q && (!tiles || strcmp(tiles, "0"))) || (all && !l);
    }
    REQUIRE(!atomic_load(cancel));
#pragma omp parallel
    {
        (void)omp_get_thread_num();
    }
    mini_engine_reset(M);
    if (opt->prepare_prompt && M->arch != DORY) {
        // Only complete system blocks are known at model selection. Leave
        // the tail for generate so the batch boundaries remain identical.
        int ids[1024];
        int prefix = prompt(NULL, ids, true) / 16 * 16;
        if (prefix < M->opt.context) {
            for (int j = 0; j < prefix; j += 16) {
                forward(ids + j, 16, false, cancel);
                REQUIRE(!atomic_load(cancel));
            }
            M->prepared = prefix;
            if (M->arch != LFM || prefix <= 256) {
                size_t size = prefix_state(M, prefix, NULL, false);
                if (size)
                    M->prefix_state = malloc(size * sizeof(float));
                if (!size || M->prefix_state) {
                    prefix_state(M, prefix, M->prefix_state, false);
                    memcpy(M->prefix_prev, M->prev, sizeof M->prev);
                    M->prefix_len = prefix;
                }
            }
        }
    }
    *err = NULL;
    return M;
}
void mini_engine_progress(Model *m, MiniProgress f, void *data) {
    m->progress = f;
    m->data = data;
}
MiniEngineStatus mini_engine_status(const Model *m) {
    return (MiniEngineStatus){m->pos, m->opt.context, m->opt.threads};
}
static bool reason(void) {
    const char *direct = getenv("MINI_LFM_DIRECT");
    return M->arch == LFM && direct && !strcmp(direct, "0");
}

static int prompt(const char *text, int *ids, bool fresh) {
    int n = 0, start = special("<|im_start|>"), end = special("<|im_end|>");
    if (fresh && M->arch != DORY) {
        if (M->arch == LFM)
            ids[n++] = 124894;
        if (M->arch == CPM)
            ids[n++] = 0;
        if (M->arch == QWEN) {
            ids[n++] = start;
            n += encode("system\nReasoning effort is set to off.", ids + n);
            ids[n++] = end;
            n += encode("\n", ids + n);
        }
        ids[n++] = start;
        n += encode(
            M->arch == LFM
                ? "system\nRespond in the language of the latest message unless asked otherwise. "
                  "Respect the context, requested format and length. Check your reasoning. "
                  "For open-ended questions, develop your answer in several steps. Explain "
                  "each key point and give a concrete example when useful. Use Markdown "
                  "where appropriate. Avoid repetition and speculation."
                : "system\nRespond in the language of the latest user message, even if it contains "
                  "foreign terms. French questions get French answers, Spanish questions get "
                  "Spanish answers, and so on. Follow explicit requests for a different language. "
                  "Give complete, accurate answers. Develop complex answers in Markdown. Keep "
                  "simple answers brief. Follow the requested length. Read typos in context. "
                  "Acknowledge receipt briefly when asked.",
            ids + n);
    } else if (M->pending >= 0)
        ids[n++] = M->pending;
    if (!fresh || M->arch != DORY) {
        ids[n++] = end;
        n += encode("\n", ids + n);
    }
    if (!text)
        return n;
    ids[n++] = start;
    n += encode("user\n", ids + n);
    n += encode(text, ids + n);
    ids[n++] = end;
    n += encode("\n", ids + n);
    ids[n++] = start;
    n += encode("assistant\n", ids + n);
    {
        ids[n++] = special("<think>");
        if (M->arch == CPM)
            n += encode("\n\n", ids + n);
        if (!reason())
            ids[n++] = special("</think>");
        if (M->arch == CPM)
            n += encode("\n\n", ids + n);
    }
    return n;
}
MiniResult mini_engine_generate(Model *m, const char *text, atomic_bool *cancel, MiniOutput output,
                           void *data) {
    return mini_engine_request(m, text, NULL, cancel, output, data);
}

static bool allowed_rows(Model *m, const MiniRequest *req) {
    m->allowed_count = 0;
    if (!req || !req->filter || !req->sparse)
        return true;
    if (!m->allowed)
        m->allowed = malloc(m->nv * sizeof(int));
    if (!m->allowed)
        return false;
    for (int id = 0; id < m->nv; ++id)
        if (req->filter(m->piece[id], false, req->state) >= 0)
            m->allowed[m->allowed_count++] = id;
    return m->allowed_count > 0;
}

static int constrained(Model *m, const MiniRequest *req, int end, int begin_think, int end_think) {
    int best = -1;
    for (int j = 0; j < (m->allowed_count ? m->allowed_count : m->nv); j++) {
        int id = m->allowed_count ? m->allowed[j] : j;
        if (id == end || id == begin_think || id == end_think ||
            (m->arch == CPM && id == 1) || (m->arch == LFM && id == 124895) ||
            (m->arch == QWEN && id == 248044))
            continue;
        if ((best < 0 || m->logits[id] > m->logits[best]) &&
            (m->allowed_count || req->filter(m->piece[id], false, req->state) >= 0))
            best = id;
    }
    return best;
}

MiniResult mini_engine_request(Model *m, const char *text, const MiniRequest *req,
                               atomic_bool *cancel, MiniOutput output, void *data) {
    M = m;
    MiniResult res = {0};
    int ids[MINI_QUESTION_BYTES + 1024];
    if (setjmp(m->fail)) {
        mini_engine_reset(m);
        return (MiniResult){.error = "Incompatible model"};
    }
    REQUIRE(strlen(text) < MINI_QUESTION_BYTES);
    double start = omp_get_wtime();
    m->allowed_count = 0;
    if (!reason() && !allowed_rows(m, req))
        return (MiniResult){.error = "No legal continuation"};
    int skip = m->prepared;
    int n = prompt(text, ids, !m->pos || skip) - skip;
    if (!skip && m->pos && m->pos + n + 32 >= m->opt.context) {
        mini_engine_reset(m);
        res.context_reset = true;
        skip = m->prepared;
        n = prompt(text, ids, true) - skip;
    }
    if (n + m->pos >= m->opt.context)
        return (MiniResult){.error = "Prompt exceeds context"};
    m->prepared = 0;
    int end = special("<|im_end|>");
    omp_set_num_threads(m->prompt_threads);
    for (int j = 0; j < n;) {
        int count = n - j < 16 ? n - j : 16;
        forward(ids + skip + j, count, j + count == n, cancel);
        j += count;
        if (atomic_load(cancel))
            goto stopped;
        if (m->progress && j < n)
            m->progress(j, n, omp_get_wtime() - start, m->data);
    }
    omp_set_num_threads(m->opt.threads);
    // A direct response already has a closed reasoning block. In optional
    // reasoning mode keep its bounded prefix out of the visible text stream.
    int begin_think = special("<think>"), end_think = special("</think>");
    if (reason()) {
        int room = m->opt.context - m->pos - 1;
        int budget = room < 96 ? room : 96;
        for (int j = 0; j <= budget; j++) {
            int next = j == budget ? end_think : choose(m);
            if (next == end || next == 124895)
                next = end_think;
            if (next == end_think && !allowed_rows(m, req))
                return (MiniResult){.error = "No legal continuation"};
            forward(&next, 1, true, cancel);
            if (atomic_load(cancel))
                goto stopped;
            if (next == end_think)
                break;
        }
    }
    m->pending = -1;
    int limit = req && req->limit > 0 ? req->limit : m->opt.max_tokens;
    for (int j = 0; j < limit; j++) {
        m->logits[begin_think] = m->logits[end_think] = -1e30f;
        int best = req && req->filter ? constrained(m, req, end, begin_think, end_think) : choose(m);
        if (best < 0)
            return (MiniResult){.error = "No legal continuation"};
        if (best == end || (m->arch == CPM && best == 1) || (m->arch == LFM && best == 124895) ||
            (m->arch == QWEN && best == 248044))
            return res;
        double now = omp_get_wtime() - start;
        if (!j)
            res.stats.first_seconds = now;
        res.stats.tokens = j + 1;
        res.stats.tokens_per_second = j ? j / (now - res.stats.first_seconds) : 0;
        output(m->piece[best], strlen(m->piece[best]), res.stats, data);
        if (req && req->filter && req->filter(m->piece[best], true, req->state) == 1) {
            m->pending = best;
            return res;
        }
        if (j + 1 == limit || m->pos >= m->opt.context) {
            m->pending = best;
            res.status = MINI_LIMIT;
            return res;
        }
        if (!allowed_rows(m, req))
            return (MiniResult){.error = "No legal continuation"};
        forward(&best, 1, true, cancel);
        if (atomic_load(cancel))
            goto stopped;
    }
    return res;
stopped:
    mini_engine_reset(m);
    res.context_reset = true;
    res.status = MINI_STOPPED;
    return res;
}
