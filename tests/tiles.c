// Alternate mapped and four-row layouts with the same input and thread team.
#include "../native/cpu/kernels/quant.h"

// Use the worker's FP flags here. The finite-value reference suite uses
// scalar expf, whereas the production FFN uses vector activation groups.
// Two independent activation groups, followed by a Q6_K down projection.
// Retain the runtime width and arithmetic of the original FFN. GCC can
// otherwise reassociate a constant-size loop under -ffast-math.
static __attribute__((noipa)) void reference_ffn(Tensor *gate, Tensor *up, Tensor *down,
                                                float *x, float *ref) {
    float a[8192], b[8192];
    mat_pair(gate, up, x, a, b, 0);
    for (int j = 0; j < gate->m; j++)
        a[j] = a[j] * (1.f / (1.f + expf(-a[j]))) * b[j];
    mat(down, a, ref, 0);
}

static int check_dense(void) {
    enum { hidden = 512, stride = D / 256 * 144 };
    static Byte rows[2 * hidden][stride], output[D][hidden / 256 * 210];
    Tensor gate = {.n=D, .m=hidden, .z=1, .type=12, .stride=stride, .p=rows[0]};
    Tensor up = gate;
    up.p = rows[hidden];
    Tensor down = {.n=hidden, .m=D, .z=1, .type=14,
                   .stride=sizeof output[0], .p=output[0]};
    unsigned seed = 21;
    for (int i = 0; i < 2 * hidden; i++)
        for (int j = 0; j < stride; j += 144) {
            for (int k = 0; k < 144; k++)
                rows[i][j + k] = rand_r(&seed);
            rows[i][j + 1] = rows[i][j + 3] = 0x10;
        }
    for (int i = 0; i < D; i++)
        for (int j = 0; j < down.stride; j += 210) {
            for (int k = 0; k < 210; k++)
                output[i][j + k] = rand_r(&seed);
            output[i][j + 209] = 0x20;
        }
    float x[D], ref[D], actual[D];
    for (int j = 0; j < D; j++)
        x[j] = (rand_r(&seed) % 255 - 127) * .013f;
    reference_ffn(&gate, &up, &down, x, ref);
    if (!dense_ffn(&gate, &up, &down, x, actual)) return 1;
    for (int j = 0; j < D; ++j)
        if (memcmp(ref + j, actual + j, sizeof(float))) {
            fprintf(stderr, "Dense FFN row %d: %a != %a\n", j, ref[j], actual[j]);
            return 1;
        }
    up.type = 14;
    if (dense_ffn(&gate, &up, &down, x, actual)) return 1;
    puts("Dense FFN passed");
    return 0;
}

static int trial(int type, int bytes, int rows, int cols, int rounds) {
    int stride = bytes * (cols / 256);
    Byte *data = malloc((size_t)rows * stride * 2);
    if (!data) return 1;
    Tensor t = {.n=cols, .m=rows, .z=2, .type=type, .stride=stride, .p=data};
    float x[8192], *ref = malloc(rows * sizeof(float)), *out = malloc(rows * sizeof(float));
    if (!ref || !out) return 1;
    unsigned seed = 43;
    for (int j = 0; j < cols; ++j)
        x[j] = (rand_r(&seed) % 251 - 125) * .013f;
    for (size_t j = 0; j < (size_t)rows * stride * 2; j += bytes) {
        for (int k = 0; k < bytes; ++k)
            data[j + k] = rand_r(&seed);
        data[j + (type == 14 ? 209 : 1)] = 0x30;
        if (type == 12) data[j + 3] = 0x32;
    }
    mat(&t, x, ref, 1);
    if (pack_projection(&t, 1)) {
        double seconds[2] = {0};
        void *packed = t.packed;
        for (int i = 0; i < 8; ++i) {
            int use = (i ^ (i >> 1)) & 1;
            t.packed = use ? packed : NULL;
            double start = omp_get_wtime();
            for (int r = 0; r < rounds; ++r)
                mat(&t, x, out, 1);
            seconds[use] += omp_get_wtime() - start;
            if (memcmp(ref, out, rows * sizeof(float))) {
                fprintf(stderr, "Mismatch in type %d\n", type);
                return 1;
            }
        }
        t.packed = packed;
        // A second expert must not see the first expert's cached tiles.
        mat(&t, x, ref, 0);
        if (!pack_projection(&t, 0)) return 1;
        mat(&t, x, out, 0);
        if (memcmp(ref, out, rows * sizeof(float))) return 1;
        printf("type %d, %d x %d, packed / original throughput %.3f\n",
               type, rows, cols, seconds[0] / seconds[1]);
        free(packed);
    }
    free(out);
    free(ref);
    free(data);
    return 0;
}

int main(int argc, char **argv) {
    (void)argv;
    omp_set_num_threads(4);
    int rounds = argc > 1 ? 64 : 1;
    return check_dense() || trial(12, 144, 7680, 2048, rounds) || trial(14, 210, 2048, 7680, rounds) ||
           trial(18, 98, 512, 2048, rounds) || trial(21, 110, 2048, 512, rounds);
}
