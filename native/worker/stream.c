#include "stream.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>

double seconds(clockid_t id) {
    struct timespec t;
    clock_gettime(id, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void resources(Stream *s, bool force) {
    double now = seconds(CLOCK_MONOTONIC);
    if (!force && now - s->wall < .9) return;
    double used = seconds(CLOCK_PROCESS_CPUTIME_ID);
    s->percent = 100 * (used - s->cpu) / (now - s->wall);
    s->wall = now;
    s->cpu = used;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        long pages;
        if (fscanf(f, "%*d %ld", &pages) == 1)
            s->rss = pages * sysconf(_SC_PAGESIZE) / 1048576.;
        fclose(f);
    }
}

// One JSON record per display update. Token boundaries may split UTF-8 characters.
static void emit(Stream *s, const char *bytes, size_t length, MiniStats stats, const MiniResult *result) {
    // A fast first token can arrive before the periodic sample. Never reuse
    // the CPU percentage from the pause between two questions.
    resources(s, result != NULL || s->last_emit == 0);
    MiniEngineStatus status = mini_engine_status(s->engine);
    printf("{\"tokens\":%d,\"rate\":%.2f,\"ttft\":%.2f,\"used\":%d,\"context\":%d,"
           "\"ram\":%.1f,\"cpu\":%.0f,\"hex\":\"", stats.tokens, stats.tokens_per_second,
           stats.first_seconds, status.used_tokens, status.context, s->rss, s->percent);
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

void stream_output(const char *p, size_t n, MiniStats stats, void *data) {
    Stream *s = data;
    double now = seconds(CLOCK_MONOTONIC);
    if (s->buffered + n > sizeof s->buffer) {
        emit(s, s->buffer, s->buffered, stats, NULL);
        s->buffered = 0;
    }
    if (n > sizeof s->buffer) {
        emit(s, p, n, stats, NULL);
        return;
    }
    if (n) memcpy(s->buffer + s->buffered, p, n);
    s->buffered += n;
    if ((n && !s->visible) || now - s->last_emit >= (n ? .033 : .125)) {
        if (n) s->visible = true;
        emit(s, s->buffer, s->buffered, stats, NULL);
        s->buffered = 0;
        s->last_emit = now;
    }
}

void stream_progress(int count, int total, double elapsed, void *data) {
    Stream *s = data;
    resources(s, !s->prompt_sampled);
    s->prompt_sampled = true;
    printf("{\"prompt\":%d,\"total\":%d,\"speed\":%.1f,\"ram\":%.1f,\"cpu\":%.0f}\n",
           count, total, elapsed > 0 ? count / elapsed : 0, s->rss, s->percent);
    fflush(stdout);
}

void stream_begin(Stream *s) {
    s->visible = false;
    s->prompt_sampled = false;
    s->last_emit = 0;
    s->buffered = 0;
    resources(s, true);
}

void stream_finish(Stream *s, const MiniResult *result) {
    emit(s, s->buffer, s->buffered, result->stats, result);
}
