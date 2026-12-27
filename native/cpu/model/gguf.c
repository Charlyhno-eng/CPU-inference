#include "model.h"
#include "tokenizer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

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
            TokenTable **dict = vocab ? &M->vocab : &M->merges;
            REQUIRE(!*dict);
            // Size the string pool exactly. Decoding only shortens strings.
            // Even at the GGUF limits, raw string offsets fit in 32 bits.
            Reader scan = *r;
            size_t bytes = 0;
            for (size_t j = 0; j < n; j++) {
                size_t len = readnum(&scan, 8);
                REQUIRE(len < sizeof s);
                take(&scan, len);
                bytes += len + 1;
            }
            unsigned capacity = 2;
            while (capacity * 3 / 4 < n)
                capacity *= 2;
            size_t header = sizeof(TokenTable) + capacity * sizeof(Entry);
            TokenTable *table = calloc(1, header + 1 + bytes * (vocab ? 2 : 1));
            REQUIRE(table);
            *dict = table;
            table->mask = capacity - 1;
            table->strings = (char *)table + header;
            size_t next = 1; // Offset zero marks an empty slot.
            char *decoded = table->strings + 1 + bytes;
            if (vocab) {
                M->nv = n;
                M->piece = calloc(n, sizeof(char *));
                REQUIRE(M->piece);
            }
            for (unsigned j = 0; j < n; j++) {
                str(r, s, sizeof s);
                Entry *e = token_slot(*dict, s);
                size_t len = strlen(s) + 1;
                REQUIRE(len <= bytes + 1 - next);
                if (vocab)
                    REQUIRE(len <= (size_t)(table->strings + 1 + 2 * bytes - decoded));
                if (!e->offset) {
                    e->offset = next;
                    memcpy(table->strings + next, s, len);
                    next += len;
                    e->id = j;
                }
                if (vocab) {
                    M->piece[j] = memcpy(decoded, s, len);
                    decode_piece(decoded);
                    decoded += len;
                }
            }
        } else if (!strcmp(key, "general.architecture")) {
            str(r, s, sizeof s);
            /* Dory2 shares physical weights across four recurrent passes. */
            int a = !strcmp(s, "lfm3")           ? LFM
                    : !strcmp(s, "minicpm5_moe") ? CPM
                    : !strcmp(s, "qwen4exp")     ? QWEN
                    : !strcmp(s, "dory2")        ? DORY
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
// Dense LFM reads the entire model every token. Use large anonymous pages
// only with ample headroom for the temporary copy and the KV cache.
static void *dense_pages(void *base, size_t len) {
#ifdef MADV_HUGEPAGE
    if (len > (2ULL << 30) || getenv("CPU_NO_THP")) return base;
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return base;
    char line[128];
    unsigned long available = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %lu", &available) == 1) break;
    fclose(f);
    if (available < 3 * (len / 1024)) return base;
    void *copy = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (copy == MAP_FAILED) return base;
    if (madvise(copy, len, MADV_HUGEPAGE) == 0) {
        // Release source mappings as we go. The file remains in the OS
        // cache and can be faulted back in if mprotect fails.
        const size_t chunk = 16u << 20;
        for (size_t pos = 0; pos < len; pos += chunk) {
            size_t bytes = len - pos < chunk ? len - pos : chunk;
            memcpy((Byte *)copy + pos, (Byte *)base + pos, bytes);
            madvise((Byte *)base + pos, bytes, MADV_DONTNEED);
        }
        if (mprotect(copy, len, PROT_READ) == 0) {
            munmap(base, len);
            return copy;
        }
    }
    munmap(copy, len);
#endif
    return base;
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
    if (!shard && M->arch == LFM) {
        size_t start = r.p - (Byte *)base;
        M->map[shard] = dense_pages(base, len);
        r = (Reader){(Byte *)M->map[shard] + start, (Byte *)M->map[shard] + len};
    }
    for (size_t j = 0; j < n; j++) {
        Tensor *t = M->tensors + M->nt++;
        t->balance_rows = M->arch == LFM;
        Reader data = r;
        take(&data, offsets[j]);
        t->p = take(&data, (size_t)t->stride * t->m * t->z);
    }
    qsort(M->tensors, M->nt, sizeof(Tensor), cmp);
}
