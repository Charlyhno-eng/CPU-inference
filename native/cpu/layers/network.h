#pragma once
#include "../state.h"

void forward(const int *ids, int count, bool logits, atomic_bool *cancel);
void dory_init(atomic_bool *cancel);
void dory_forward(const int *ids, int count, bool logits, atomic_bool *cancel);
void dory_reset(void);
