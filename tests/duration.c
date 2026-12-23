// Exercise the same native output, CPU placement and context reuse as the chat.
#define main chat_main
#include "../native/worker.c"
#undef main

typedef struct { double time, cpu; } Sample;

static Sample sample(void) {
    return (Sample){seconds(CLOCK_MONOTONIC), seconds(CLOCK_PROCESS_CPUTIME_ID)};
}

static double load(Sample a, Sample b) {
    return 100 * (b.cpu - a.cpu) / (b.time - a.time);
}

static Sample first;
static int first_token;

static void measure(const char *p, size_t n, MiniStats stats, void *data) {
    if (!first_token && stats.tokens) {
        first = sample();
        first_token = stats.tokens;
    }
    output(p, n, stats, data);
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    void *module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module || !(api = dlsym(module, "mini_engine_api_v3"))) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    MiniOptions options = {.model_path = argv[2], .context = atoi(argv[3]),
        .max_tokens = atoi(argv[4]), .seed = 42, .greedy = true, .quiet_backend = true};
    const char *error = NULL;
    engine = api->open(&options, &cancel, &error);
    if (!engine) {
        fprintf(stderr, "%s\n", error ? error : "open failed");
        return 1;
    }
    MiniSetProgress *set = dlsym(module, "mini_engine_progress");
    if (set) (*set)(engine, progress, NULL);
    if (strstr(argv[1], "/lfm.so") && api->status(engine).threads == 4)
        pin_lfm_threads();
    const char *topics[] = {"rainbows", "ocean tides", "volcanoes", "glaciers",
        "coral reefs", "solar eclipses", "auroras", "thunderstorms", "geysers",
        "desert dunes", "tropical cyclones", "ocean currents", "caves", "clouds",
        "river deltas", "tectonic plates", "moon phases", "the water cycle",
        "seasons", "forest ecosystems", "wind patterns", "fossils", "ocean waves",
        "mountain ranges", "lakes"};
    fprintf(stderr, "turn,context,tokens,first_token,pre_s,pre_cpu_pct,decode_s,decode_cpu_pct,cpu_ms_token,rate,idle_pct,threads,rss_mib,display_pct,reset\n");
    for (int i = 0; i <= atoi(argv[5]); i++) {
        char prompt[512];
        snprintf(prompt, sizeof prompt, "Write a detailed 600-word science article for students about %s. Explain the mechanisms with examples.", topics[i % (sizeof topics / sizeof *topics)]);
        first_token = 0;
        buffered = 0;
        last_emit = 0;
        resources(true);
        Sample start = sample();
        MiniResult r = api->generate(engine, prompt, &cancel, measure, NULL);
        Sample end = sample();
        if (r.error || !first_token || r.stats.tokens <= first_token) {
            fprintf(stderr, "Invalid turn %d: %s (%d tokens)\n", i, r.error ? r.error : "short", r.stats.tokens);
            return 1;
        }
        emit(buffer, buffered, r.stats, &r);
        MiniEngineStatus s = api->status(engine);
        Sample idle = sample();
        usleep(500000);
        Sample next = sample();
        fprintf(stderr, "%d,%d,%d,%d,%.4f,%.2f,%.4f,%.2f,%.3f,%.2f,%.2f,%d,%.1f,%.0f,%d\n",
            i, s.used_tokens, r.stats.tokens, first_token, first.time-start.time, load(start,first),
            end.time-first.time, load(first,end), 1000*(end.cpu-first.cpu)/(r.stats.tokens-first_token),
            r.stats.tokens_per_second,load(idle,next),s.threads,rss,percent,r.context_reset);
    }
    api->close(engine);
}
