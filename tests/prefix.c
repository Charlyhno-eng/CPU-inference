// Exercise the worker's background preparation and new-chat reset with real
// weights. Compare text and positions to a fresh, unprepared greedy run.
#include "../native/engine.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    char text[8192];
    size_t size;
    int pos;
} Answer;

static void collect(const char *p, size_t n, MiniStats stats, void *data) {
    (void)stats;
    Answer *answer = data;
    if (answer->size + n <= sizeof answer->text)
        memcpy(answer->text + answer->size, p, n);
    answer->size += n;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    MiniOptions opt = {.model_path = argv[1], .context = 512, .max_tokens = 12,
                       .greedy = true, .seed = 42};
    atomic_bool cancel = false;
    Answer baseline = {0};
    for (int prepared = 0; prepared <= 1; prepared++) {
        const char *error = NULL;
        opt.prepare_prompt = prepared;
        MiniEngine *m = mini_engine_open(&opt, &cancel, &error);
        if (!m) {
            fprintf(stderr, "%s\n", error);
            return 1;
        }
        int prefix = mini_engine_status(m).used_tokens;
        if ((prepared && (!prefix || prefix % 16)) || (!prepared && prefix))
            return 1;
        for (int turn = 0; turn <= prepared; turn++) {
            Answer a = {0};
            MiniResult r = mini_engine_generate(m, "Explain how a rainbow forms.", &cancel, collect, &a);
            a.pos = mini_engine_status(m).used_tokens;
            if (r.error || !a.size || a.size > sizeof a.text)
                return 1;
            if (!prepared)
                baseline = a;
            else if (a.pos != baseline.pos || a.size != baseline.size ||
                     memcmp(a.text, baseline.text, a.size)) {
                fprintf(stderr, "Prepared answer diverged on turn %d\n", turn);
                return 1;
            }
            printf("prefix %d, turn %d, first token %.3f s\n", prefix, turn, r.stats.first_seconds);
            if (prepared && !turn) {
                // Force the LFM sliding window to overwrite its prefix.
                if (strstr(argv[1], "LFM3")) {
                    char long_text[401];
                    for (int j = 0; j < 200; j++)
                        memcpy(long_text + 2 * j, " b", 2);
                    long_text[400] = 0;
                    r = mini_engine_generate(m, long_text, &cancel, collect, &a);
                    if (r.error || mini_engine_status(m).used_tokens <= 256)
                        return 1;
                }
                mini_engine_reset(m);
                if (mini_engine_status(m).used_tokens != prefix)
                    return 1;
            }
        }
        mini_engine_close(m);
    }
    puts("Prefix reuse passed");
}
