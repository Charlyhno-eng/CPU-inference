#include "tokenizer.h"

#include <ctype.h>

static unsigned hash(const char *s) {
    unsigned h = 2166136261u;
    while (*s)
        h = (h ^ (unsigned char)*s++) * 16777619;
    return h;
}
Entry *token_slot(TokenTable *dict, const char *s) {
    unsigned h = hash(s) & dict->mask;
    while (dict->slots[h].offset && strcmp(s, dict->strings + dict->slots[h].offset))
        h = (h + 1) & dict->mask;
    return dict->slots + h;
}
// Map GPT-2's printable Unicode alphabet back to original bytes.
void decode_piece(char *s) {
    unsigned char *p = (void *)s;
    while (*p) {
        int c = *p++;
        if (c >= 192 && c < 224 && *p) {
            c = ((c & 31) << 6) | (*p++ & 63);
            if (c >= 256 && c <= 323) {
                int a = c - 256;
                c = a < 33 ? a : a < 67 ? a + 94 : 173;
            }
        }
        *s++ = c ? c : 0xff;
    }
    *s = 0;
}

int special(const char *s) {
    Entry *e = token_slot(M->vocab, s);
    REQUIRE(e->offset);
    return e->id;
}
static int alphabet(unsigned c, char *s) {
    unsigned u = c < 33 ? 256 + c : c >= 127 && c <= 160 ? 256 + c - 94 : c == 173 ? 323 : c;
    if (u < 128) {
        *s = u;
        return 1;
    }
    s[0] = 192 | (u >> 6);
    s[1] = 128 | (u & 63);
    return 2;
}
int encode(const char *text, int *ids) {
    const Byte *p = (void *)text;
    int count = 0;
    while (*p) {
        const Byte *a = p;
        if (*p == ' ' && p[1] && !isspace(p[1]) && !isdigit(p[1]))
            p++;
        if (isalpha(*p) || *p >= 128) {
            while (p - a < 128 && (isalpha(*p) || *p >= 128))
                p++;
        } else if (isdigit(*p)) {
            p++;
            if (M->arch != QWEN)
                while (p - a < 3 && isdigit(*p))
                    p++;
        } else if (isspace(*p)) {
            p++;
            while (p - a < 128 && isspace(*p) && !(*p == ' ' && p[1] && !isspace(p[1])))
                p++;
        } else {
            p++;
            while (p - a < 128 && ispunct(*p))
                p++;
        }
        char buf[258];
        int start[130], n = 0, b = 0;
        while (a < p) {
            start[n++] = b;
            b += alphabet(*a++, buf + b);
        }
        start[n] = b;
        buf[b] = 0;
        if (M->arch == LFM) {
            Entry *whole = token_slot(M->vocab, buf);
            if (whole->offset) {
                ids[count++] = whole->id;
                continue;
            }
        }
        while (n > 1) {
            int best = -1, rank = TABLE;
            for (int j = 0; j < n - 1; j++) {
                // Merge ranks are keyed by both symbols, including the split point.
                char pair[260];
                int left = start[j + 1] - start[j], right = start[j + 2] - start[j + 1];
                memcpy(pair, buf + start[j], left);
                pair[left] = ' ';
                memcpy(pair + left + 1, buf + start[j + 1], right);
                pair[left + right + 1] = 0;
                Entry *e = token_slot(M->merges, pair);
                if (e->offset && e->id < rank) {
                    rank = e->id;
                    best = j;
                }
            }
            if (best < 0)
                break;
            memmove(start + best + 1, start + best + 2, (n - best - 1) * sizeof(int));
            n--;
        }
        for (int j = 0; j < n; j++) {
            int end = start[j + 1];
            char saved = buf[end];
            buf[end] = 0;
            ids[count++] = special(buf + start[j]);
            buf[end] = saved;
        }
    }
    return count;
}
