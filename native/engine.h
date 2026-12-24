// Interface shared by the chat worker and the benchmark.
#ifndef MINI_ENGINE_H
#define MINI_ENGINE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { MINI_QUESTION_BYTES = 65536 };

typedef struct MiniEngine MiniEngine;

typedef struct {
    const char *model_path;
    int threads; // Zero selects a thread count of four.
    int context;
    int max_tokens;
    uint32_t seed;
    bool greedy;
    bool prepare_prompt;
} MiniOptions;

typedef struct {
    int tokens;
    double tokens_per_second;
    double first_seconds;
} MiniStats;

typedef enum {
    MINI_DONE,
    MINI_LIMIT,
    MINI_STOPPED,
} MiniStatus;

typedef struct {
    MiniStatus status;
    MiniStats stats;
    bool context_reset;
    const char *error;
} MiniResult;

typedef struct {
    int used_tokens;
    int context;
    int threads;
} MiniEngineStatus;

typedef void (*MiniOutput)(const char *bytes, size_t length, MiniStats stats, void *data);

typedef void (*MiniProgress)(int processed, int total, double seconds, void *data);

MiniEngine *mini_engine_open(const MiniOptions *, atomic_bool *, const char **);
void mini_engine_close(MiniEngine *);
void mini_engine_reset(MiniEngine *);
void mini_engine_progress(MiniEngine *, MiniProgress, void *);
MiniEngineStatus mini_engine_status(const MiniEngine *);
MiniResult mini_engine_generate(MiniEngine *, const char *, atomic_bool *, MiniOutput, void *);

#endif
