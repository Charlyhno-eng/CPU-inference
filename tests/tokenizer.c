// Exercise GGUF token storage without downloading weights.
#include "../native/cpu/model/model.h"
#include "../native/cpu/model/tokenizer.h"
#include <assert.h>
#include <sys/mman.h>
#include <unistd.h>

Model *model;

static void string_field(FILE *file, const char *s) {
    uint64_t len = strlen(s);
    fwrite(&len, sizeof len, 1, file);
    fwrite(s, 1, len, file);
}

static void dictionary(FILE *file, const char *key, const char **items, uint64_t count) {
    string_field(file, key);
    uint32_t types[] = {9, 8};
    fwrite(types, sizeof types, 1, file);
    fwrite(&count, sizeof count, 1, file);
    for (size_t i = 0; i < count; ++i)
        string_field(file, items[i]);
}

int main(void) {
    char path[] = "/tmp/cpu-tokenizer-XXXXXX";
    FILE *file = fdopen(mkstemp(path), "wb");
    assert(file);
    uint64_t counts[] = {0, 2};
    fwrite("GGUF\003\0\0\0", 1, 8, file);
    fwrite(counts, sizeof counts, 1, file);
    const char *tokens[] = {"a", "b", "ab", "ab", "Ġa", ""};
    const char *merges[] = {"a b", "a b"};
    dictionary(file, "tokenizer.ggml.tokens", tokens, 6);
    dictionary(file, "tokenizer.ggml.merges", merges, 2);
    while (ftell(file) % 32)
        fputc(0, file);
    fclose(file);

    M = calloc(1, sizeof *M);
    if (setjmp(M->fail)) {
        unlink(path);
        return 1;
    }
    load_model(path, 0);
    unlink(path);
    int ids[4];
    assert(encode("ab", ids) == 1 && ids[0] == 2);
    assert(token_slot(M->merges, "a b")->id == 0);
    assert(!token_slot(M->vocab, "missing")->offset);
    assert(special("") == 5 && special("Ġa") == 4);
    assert(!strcmp(M->piece[4], " a") && !strcmp(M->piece[3], "ab"));
    munmap(M->map[0], M->size[0]);
    free(M->vocab);
    free(M->merges);
    free(M->piece);
    free(M);
    puts("Tokenizer passed");
}
