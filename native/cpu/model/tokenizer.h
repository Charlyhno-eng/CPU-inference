#pragma once
#include "../state.h"

Entry *token_slot(Entry *dict, const char *s);
void decode_piece(char *s);
int encode(const char *text, int *ids);
int special(const char *s);
