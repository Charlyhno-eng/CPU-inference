#pragma once
#include "../engine.h"
#include <time.h>

typedef struct {
    MiniEngine *engine;
    double wall, cpu, percent, rss, last_emit;
    char buffer[8192];
    size_t buffered;
    bool visible, prompt_sampled;
} Stream;

double seconds(clockid_t id);
void stream_begin(Stream *stream);
void stream_progress(int count, int total, double elapsed, void *data);
void stream_output(const char *p, size_t n, MiniStats stats, void *data);
void stream_finish(Stream *stream, const MiniResult *result);
