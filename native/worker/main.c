#define _GNU_SOURCE
#include "stream.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static atomic_bool cancel;
static MiniEngine *engine;
static Stream stream;

static void stop(int sig) {
    (void)sig;
    atomic_store(&cancel, true);
}

// Reproduce the original line-oriented output path for the paired benchmark.
static void direct(const char *p, size_t n, MiniStats stats, void *data) {
    (void)stats;
    (void)data;
    if (n) {
        fwrite(p, 1, n, stdout);
        fflush(stdout);
    }
}

static int benchmark(void) {
    const char *prompt = "Explain how a rainbow forms and why the colors appear in order.";
    const char *order = "WABBA";
    for (int i = 0; order[i]; i++) {
        mini_engine_reset(engine);
        stream_begin(&stream);
        bool web = order[i] == 'B';
        MiniResult r = mini_engine_generate(engine, prompt, &cancel, web ? stream_output : direct, &stream);
        if (r.error || !r.stats.tokens) return 1;
        if (web) stream_finish(&stream, &r);
        fprintf(stderr, "%c %d tokens %.2f tok/s TTFT %.2f s\n", order[i],
                r.stats.tokens, r.stats.tokens_per_second, r.stats.first_seconds);
    }
    return 0;
}

int main(int argc, char **argv) {
    bool bench = argc == 5 && !strcmp(argv[4], "--compare");
    bool prepare = argc == 5 && !strcmp(argv[4], "--prepare");
    if (argc != 4 && !bench && !prepare) return 2;
    signal(SIGUSR1, stop);
    bool lfm = !strcmp(argv[1], "lfm");
    MiniOptions options = {.model_path = argv[2], .context = atoi(argv[3]),
        .max_tokens = lfm ? 4096 : 1024, .seed = UINT32_MAX,
        .prepare_prompt = prepare};
    // Reproducible browser/direct comparisons retain the normal chat sampler.
    if (getenv("CPU_CHAT_REPLAY") && !strcmp(getenv("CPU_CHAT_REPLAY"), "1")) {
        options.seed = 42;
        options.max_tokens = 128;
    }
    if (bench) {
        options.greedy = true;
        options.seed = 42;
        options.max_tokens = 48;
    }
    const char *error = NULL;
    engine = mini_engine_open(&options, &cancel, &error);
    if (!engine) {
        if (atomic_load(&cancel)) {
            puts("{\"done\":true,\"cancelled\":true}");
            return 0;
        }
        fprintf(stderr, "%s\n", error ? error : "Loading interrupted");
        return 1;
    }
    stream.engine = engine;
    mini_engine_progress(engine, stream_progress, &stream);
    if (bench) {
        int status = benchmark();
        mini_engine_close(engine);
        return status;
    }
    char question[MINI_QUESTION_BYTES];
    unsigned length;
    while (scanf("%u", &length) == 1 && getchar() == '\n' && length < sizeof question) {
        if (fread(question, 1, length, stdin) != length) break;
        question[length] = 0;
        if (!length) {
            mini_engine_reset(engine);
            continue;
        }
        stream_begin(&stream);
        MiniResult result = mini_engine_generate(engine, question, &cancel, stream_output, &stream);
        atomic_store(&cancel, false);
        stream_finish(&stream, &result);
    }
    mini_engine_close(engine);
    return 0;
}
