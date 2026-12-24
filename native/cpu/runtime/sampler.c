#include "sampler.h"

// Preserve LFM3ngine's chat settings without a sampler runtime. Benchmarks
// always choose the maximum logit. Only generated tokens enter the penalty window.
int choose(Model *m) {
    float *scores = m->logits;
    if (m->opt.greedy || m->arch != LFM) {
        int best = 0;
        for (int k = 1; k < m->nv; k++)
            if (scores[k] > scores[best])
                best = k;
        return best;
    }
    for (int j = 0; j < m->recent_count; j++) {
        int id = m->recent[j];
        bool seen = false;
        for (int l = 0; l < j; l++)
            if (m->recent[l] == id)
                seen = true;
        if (!seen)
            scores[id] *= scores[id] < 0 ? 1.03f : 1 / 1.03f;
    }
    enum { K = 50 };
    int ids[K], n = 0;
    for (int j = 0; j < m->nv; j++) {
        if (n == K && scores[j] <= scores[ids[K - 1]])
            continue;
        int k = n < K ? n++ : K - 1;
        while (k && scores[ids[k - 1]] < scores[j]) {
            ids[k] = ids[k - 1];
            k--;
        }
        ids[k] = j;
    }
    float total = 0, prob[K];
    for (int j = 0; j < K; j++) {
        prob[j] = expf(10 * (scores[ids[j]] - scores[ids[0]]));
        total += prob[j];
    }
    float draw = total * ((double)rand_r(&m->opt.seed) / (RAND_MAX + 1.0));
    int pick = 0;
    while (pick < K - 1 && draw >= prob[pick])
        draw -= prob[pick++];
    int id = ids[pick];
    m->recent[m->cursor++ % 64] = id;
    if (m->recent_count < 64)
        m->recent_count++;
    return id;
}
