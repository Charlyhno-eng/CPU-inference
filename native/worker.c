#define _GNU_SOURCE
#include "engine.h"
#include <dirent.h>
#include <sched.h>
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// On four-core SMT systems, avoid migrating the four LFM3 threads between
// physical cores. Respect pre-existing CPU restrictions and other topologies.
static void pin_lfm_threads(void) {
    cpu_set_t allowed;
    if (getenv("CPU_NO_PIN") || sched_getaffinity(0, sizeof allowed, &allowed) ||
        CPU_COUNT(&allowed) != 8) return;
    int cores[4], count = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        char path[128];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE *f = fopen(path, "r");
        if (!f) return;
        int first, second;
        char end;
        int fields = fscanf(f, "%d,%d%c", &first, &second, &end);
        fclose(f);
        if (fields != 3 || end != '\n' || first < 0 || second >= CPU_SETSIZE ||
            second <= first || !CPU_ISSET(first, &allowed) || !CPU_ISSET(second, &allowed)) return;
        if (cpu == second) {
            if (count == 4) return;
            cores[count++] = cpu;
        }
    }
    if (count != 4) return;

    DIR *dir = opendir("/proc/self/task");
    if (!dir) return;
    int tids[5], n = 0;
    struct dirent *entry;
    while (n < 5 && (entry = readdir(dir))) {
        int tid = atoi(entry->d_name);
        if (tid > 0) tids[n++] = tid;
    }
    closedir(dir);
    if (n != 4) return;
    for (int i = 0; i < n; i++) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cores[i], &set);
        if (sched_setaffinity(tids[i], sizeof set, &set)) {
            for (int j = 0; j < i; j++) sched_setaffinity(tids[j], sizeof allowed, &allowed);
            return;
        }
    }
}

static atomic_bool cancel;
static const MiniEngineApi *api;
static MiniEngine *engine;
static double wall, cpu, percent, rss, last_emit;

static void stop(int sig) {
    (void)sig;
    atomic_store(&cancel, true);
}

static double seconds(clockid_t id) {
    struct timespec t;
    clock_gettime(id, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void resources(bool force) {
    double now = seconds(CLOCK_MONOTONIC);
    if (!force && now - wall < .9) return;
    double used = seconds(CLOCK_PROCESS_CPUTIME_ID);
    percent = 100 * (used - cpu) / (now - wall);
    wall = now;
    cpu = used;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        long pages;
        if (fscanf(f, "%*d %ld", &pages) == 1)
            rss = pages * sysconf(_SC_PAGESIZE) / 1048576.;
        fclose(f);
    }
}

// One JSON record per display update. Token boundaries may split UTF-8 characters.
static void emit(const char *bytes, size_t length, MiniStats stats, const MiniResult *result) {
    // A fast first token can arrive before the periodic sample. Never reuse
    // the CPU percentage from the pause between two questions.
    resources(result != NULL || last_emit == 0);
    MiniEngineStatus s = api->status(engine);
    printf("{\"tokens\":%d,\"rate\":%.2f,\"ttft\":%.2f,\"used\":%d,\"context\":%d,"
           "\"ram\":%.1f,\"cpu\":%.0f,\"hex\":\"", stats.tokens, stats.tokens_per_second,
           stats.first_seconds, s.used_tokens, s.context, rss, percent);
    for (size_t i = 0; i < length; i++) printf("%02x", (unsigned char)bytes[i]);
    putchar('"');
    if (result) {
        printf(",\"done\":true,\"status\":%d,\"reset\":%d", result->status, result->context_reset);
        if (result->error) {
            fprintf(stderr, "%s\n", result->error);
            printf(",\"error\":\"Generation failed.\"");
        }
    }
    puts("}");
    fflush(stdout);
}

static char buffer[8192];
static size_t buffered;
static bool visible;

static void output(const char *p, size_t n, MiniStats stats, void *data) {
    (void)data;
    double now = seconds(CLOCK_MONOTONIC);
    if (buffered + n > sizeof buffer) {
        emit(buffer, buffered, stats, NULL);
        buffered = 0;
    }
    if (n > sizeof buffer) {
        emit(p, n, stats, NULL);
        return;
    }
    if (n) memcpy(buffer + buffered, p, n);
    buffered += n;
    if ((n && !visible) || now - last_emit >= (n ? .033 : .125)) {
        if (n) visible = true;
        emit(buffer, buffered, stats, NULL);
        buffered = 0;
        last_emit = now;
    }
}

static void progress(int count, int total, double elapsed, void *data) {
    (void)data;
    resources(false);
    printf("{\"prompt\":%d,\"total\":%d,\"speed\":%.1f,\"ram\":%.1f,\"cpu\":%.0f}\n",
           count, total, elapsed > 0 ? count / elapsed : 0, rss, percent);
    fflush(stdout);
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
        api->reset(engine);
        visible = false;
        last_emit = 0;
        buffered = 0;
        bool web = order[i] == 'B';
        MiniResult r = api->generate(engine, prompt, &cancel, web ? output : direct, NULL);
        if (r.error || !r.stats.tokens) return 1;
        if (web) emit(buffer, buffered, r.stats, &r);
        fprintf(stderr, "%c %d tokens %.2f tok/s TTFT %.2f s\n", order[i],
                r.stats.tokens, r.stats.tokens_per_second, r.stats.first_seconds);
    }
    return 0;
}

int main(int argc, char **argv) {
    bool bench = argc == 5 && !strcmp(argv[4], "--compare");
    if (argc != 4 && !bench) return 2;
    signal(SIGUSR1, stop);
    void *module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module || !(api = dlsym(module, "mini_engine_api_v3"))) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    const char *name = strrchr(argv[1], '/');
    bool lfm = !strcmp(name ? name + 1 : argv[1], "lfm.so");
    MiniOptions options = {.model_path = argv[2], .context = atoi(argv[3]),
        .max_tokens = lfm ? 4096 : 1024, .seed = UINT32_MAX, .quiet_backend = true};
    if (bench) {
        options.greedy = true;
        options.seed = 42;
        options.max_tokens = 48;
    }
    const char *error = NULL;
    resources(false);
    engine = api->open(&options, &cancel, &error);
    if (!engine) {
        if (atomic_load(&cancel)) {
            puts("{\"done\":true,\"cancelled\":true}");
            return 0;
        }
        fprintf(stderr, "%s\n", error ? error : "Loading interrupted");
        return 1;
    }
    MiniSetProgress *set = dlsym(module, "mini_engine_progress");
    if (set) (*set)(engine, progress, NULL);
    if (bench) {
        int status = benchmark();
        api->close(engine);
        return status;
    }
    if (lfm && api->status(engine).threads == 4) pin_lfm_threads();
    char question[MINI_QUESTION_BYTES];
    unsigned length;
    while (scanf("%u", &length) == 1 && getchar() == '\n' && length < sizeof question) {
        if (fread(question, 1, length, stdin) != length) break;
        question[length] = 0;
        if (!length) {
            api->reset(engine);
            continue;
        }
        visible = false;
        last_emit = 0;
        resources(true);
        MiniResult result = api->generate(engine, question, &cancel, output, NULL);
        atomic_store(&cancel, false);
        emit(buffer, buffered, result.stats, &result);
        buffered = 0;
    }
    api->close(engine);
    return 0;
}
