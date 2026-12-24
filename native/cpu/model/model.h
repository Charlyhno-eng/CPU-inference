#pragma once
#include "../state.h"

Tensor *tensor(int i, const char *name);
void load_model(const char *path, int shard);
void validate_layout(void);

#define T(s) tensor(i, s ".weight")
#define W(s) ((const float *)T(s)->p)
