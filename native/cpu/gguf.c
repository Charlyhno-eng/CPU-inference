#include "cpu.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <ctype.h>
typedef struct {
    const Byte *p, *end;
} Reader;
static const Byte *take(Reader *r, size_t n) {
    REQUIRE(n <= (size_t)(r->end - r->p));
    const Byte *p = r->p;
    r->p += n;
    return p;
}
static uint64_t readnum(Reader *r, int n) {
    uint64_t x = 0;
    memcpy(&x, take(r, n), n);
    return x;
}
static void str(Reader *r, char *s, size_t cap) {
    size_t n = readnum(r, 8);
    REQUIRE(n < cap);
    memcpy(s, take(r, n), n);
    s[n] = 0;
}
static unsigned hash(const char *s) {
    unsigned h = 2166136261u;
    while (*s)
        h = (h ^ (unsigned char)*s++) * 16777619;
    return h % (unsigned)TABLE;
}
static Entry *slot(Entry *dict, const char *s) {
    unsigned h = hash(s);
    while (dict[h].s && strcmp(s, dict[h].s))
        h = (h + 1) % TABLE;
    return dict + h;
}
// Map GPT-2's printable Unicode alphabet back to original bytes.
static void decode(char *s) {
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
static void metadata(Reader *r) {
    char key[256], s[8192];
    str(r, key, sizeof key);
    int t = readnum(r, 4);
    uint64_t n = 1;
    if (t == 9) {
        t = readnum(r, 4);
        n = readnum(r, 8);
    }
    REQUIRE(t >= 0 && t < 13 && t != 9 && n < 10000000);
    if (t == 8) {
        bool vocab = !strcmp(key, "tokenizer.ggml.tokens"),
             merge = !strcmp(key, "tokenizer.ggml.merges");
        if (vocab || merge) {
            REQUIRE(n < TABLE * 3 / 4);
            Entry **dict = vocab ? &M->vocab : &M->merges;
            REQUIRE(!*dict);
            *dict = calloc(TABLE, sizeof(Entry));
            REQUIRE(*dict);
            if (vocab) {
                M->nv = n;
                M->piece = calloc(n, sizeof(char *));
                REQUIRE(M->piece);
            }
            for (unsigned j = 0; j < n; j++) {
                str(r, s, sizeof s);
                Entry *e = slot(*dict, s);
                if (!e->s) {
                    e->s = strdup(s);
                    REQUIRE(e->s);
                    e->id = j;
                }
                if (vocab) {
                    M->piece[j] = strdup(s);
                    REQUIRE(M->piece[j]);
                    decode(M->piece[j]);
                }
            }
        } else if (!strcmp(key, "general.architecture")) {
            str(r, s, sizeof s);
            int a = !strcmp(s, "lfm3")           ? LFM
                    : !strcmp(s, "minicpm5_moe") ? CPM
                    : !strcmp(s, "qwen4exp")     ? QWEN
                                                 : 0;
            REQUIRE(a && (!M->arch || a == M->arch));
            M->arch = a;
        } else
            for (size_t j = 0; j < n; j++)
                take(r, readnum(r, 8));
    } else {
        int width = (int[]){1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}[t];
        uint64_t *a = !strcmp(key, "qwen4exp.ple.layer_multipliers")  ? M->mult
                      : !strcmp(key, "qwen4exp.ple.head_offsets")     ? M->offset
                      : !strcmp(key, "qwen4exp.ple.head_vocab_sizes") ? M->mod
                                                                      : NULL;
        if (a) {
            REQUIRE(n == (a == M->mult ? 3 : 16));
            for (unsigned j = 0; j < n; j++)
                a[j] = readnum(r, width);
        } else
            take(r, n * width);
    }
}
static int cmp(const void *a, const void *b) { return strcmp(a, b); }
Tensor *tensor(int i, const char *name) {
    char key[96];
    if (i < 0)
        snprintf(key, sizeof key, "%s", name);
    else
        snprintf(key, sizeof key, "blk.%d.%s", i, name);
    Tensor *t = bsearch(key, M->tensors, M->nt, sizeof(Tensor), cmp);
    if (!t)
        fprintf(stderr, "Missing %s\n", key);
    REQUIRE(t);
    return t;
}
void load_model(const char *path, int shard) {
    int fd = open(path, O_RDONLY);
    REQUIRE(fd >= 0);
    off_t len = lseek(fd, 0, SEEK_END);
    void *base = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    REQUIRE(base != MAP_FAILED);
    // Only 16 short rows are used per token in the 11 GB PLE shard.
    if (shard)
        madvise(base, len, MADV_RANDOM);
    M->map[shard] = base;
    M->size[shard] = len;
    Reader r = {base, (Byte *)base + len};
    REQUIRE(!memcmp(take(&r, 4), "GGUF", 4) && readnum(&r, 4) == 3);
    size_t n = readnum(&r, 8), k = readnum(&r, 8);
    REQUIRE(n <= 1024u - M->nt && k < 10000);
    for (size_t j = 0; j < k; j++)
        metadata(&r);
    size_t offsets[1024];
    for (size_t j = 0; j < n; j++) {
        Tensor *t = M->tensors + M->nt + j;
        str(&r, t->name, sizeof t->name);
        unsigned dims = readnum(&r, 4);
        REQUIRE(dims >= 1 && dims <= 3);
        t->n = readnum(&r, 8);
        t->m = dims > 1 ? readnum(&r, 8) : 1;
        t->z = dims > 2 ? readnum(&r, 8) : 1;
        t->type = readnum(&r, 4);
        offsets[j] = readnum(&r, 8);
        static const int bytes[31] = {[0] = 1024, [1] = 512,  [8] = 272, [12] = 144,
                                      [13] = 176, [14] = 210, [18] = 98, [20] = 144,
                                      [21] = 110, [23] = 136, [30] = 512};
        REQUIRE(t->type >= 0 && t->type <= 30 && bytes[t->type] && t->n > 0 && t->n <= 16384 &&
                t->m > 0 && t->m <= 170000000 && t->z > 0 && t->z <= 256);
        t->stride = t->n * bytes[t->type] / 256;
    }
    take(&r, (-(uintptr_t)r.p) & 31);
    for (size_t j = 0; j < n; j++) {
        Tensor *t = M->tensors + M->nt++;
        Reader data = r;
        take(&data, offsets[j]);
        t->p = take(&data, (size_t)t->stride * t->m * t->z);
    }
    qsort(M->tensors, M->nt, sizeof(Tensor), cmp);
}
int special(const char *s) {
    Entry *e = slot(M->vocab, s);
    REQUIRE(e->s);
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
            Entry *whole = slot(M->vocab, buf);
            if (whole->s) {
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
                Entry *e = slot(M->merges, pair);
                if (e->s && e->id < rank) {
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
