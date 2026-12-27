// Compare each vector dot product against expanded GGUF weights, with exactly
// representable integer inputs so the activation quantizer introduces no error.
#include "../native/cpu/kernels/kv.h"
static int check_projections(void) {
    // All eight signed levels are exactly representable in both formats.
    // The asymmetric pattern exercises every position of the packed codes.
    static Byte data[2 * D][144];
    Tensor t = {.n = 256, .m = D, .z = 1, .type = 12, .stride = 144, .p = data[0]};
    float x[5 * 256], ref[D], a[D], b[D], batch[5 * D];
    for (int r = 0; r < 2 * D; r++) {
        Byte *p = data[r];
        p[1] = p[3] = 0x3c; // FP16 one
        memset(p + 4, 1, 4);
        memset(p + 8, 4, 4);
        memset(p + 12, 0x41, 4);
        for (int j = 0; j < 128; j++)
            p[16 + j] = ((r + j + j / 4) % 8) | (((r + 3*j + j / 8) % 8) << 4);
    }
    for (int j = 0; j < 5 * 256; j++)
        x[j] = j % 256 == 0 ? 127 : (j * 17) % 253 - 126;
    mat(&t, x, ref, 0);
    mat_pair(&t, &t, x, a, b, 0);
    if (memcmp(a, ref, sizeof a) || memcmp(b, ref, sizeof b))
        return 1;
    t.balance_rows = true;
    mat_pair(&t, &t, x, a, b, 0);
    if (memcmp(a, ref, sizeof a) || memcmp(b, ref, sizeof b))
        return 1;
    t.z = 2;
    data[D][16] ^= 0x11;
    expert_mat(&t, x, batch, 5, 1);
    for (int k = 0; k < 5; k++) {
        mat(&t, x + k * 256, a, 1);
        if (memcmp(a, batch + k * D, sizeof a))
            return 1;
    }
    puts("Paired and grouped projections passed");
    return 0;
}

static int check_selected(void) {
    // Partial last slice, a zero row and forced stop tokens.
    enum { rows = 1057, stride = D / 256 * 210 };
    static Byte data[rows][stride];
    Tensor t = {.n = D, .m = rows, .z = 1, .type = 14, .stride = stride, .p = data[0]};
    float x[D], ref[rows], screened[rows];
    for (int j = 0; j < D; j++)
        x[j] = (j * 17) % 253 - 126;
    for (int r = 1; r < rows; r++)
        for (int j = 0; j < stride; j += 210) {
            for (int k = 0; k < 208; k++)
                data[r][j + k] = rand() & 255;
            data[r][j + 209] = 0x30;
        }
    int special[] = {0, 1000, rows - 1};
    mat(&t, x, ref, 0);
    t.balance_rows = true;
    mat(&t, x, screened, 0);
    if (memcmp(ref, screened, sizeof ref)) return 1;
    selected_rows(&t, x, screened, special, 3);
    for (int j = 0; j < 3; j++)
        if (screened[special[j]] != ref[special[j]])
            return 1;
    puts("Vocabulary projection passed");
    return 0;
}

// Compare fused and independent projections, including odd Q8 row counts,
// mixed formats and non-aligned OpenMP partitions.
static int check_attention(void) {
    enum { rows = 263, width = 512 };
    Byte data[rows][544];
    Tensor q = {.type = 8, .n = width, .m = rows, .z = 1, .stride = 544, .p = data[0]};
    Tensor k = q;
    k.m = 128;
    Tensor v = {.type = 14, .n = width, .m = 64, .z = 1, .stride = 420, .p = data[0]};
    float x[5 * width], ref[5 * rows], a[5 * rows], b[5 * 128], c[5 * 64];
    int ids[rows];
    for (int i = 0; i < width; ++i)
        x[i] = (rand() % 255 - 127) * .013f;
    Byte *bytes = (Byte *)data;
    for (size_t i = 0; i < sizeof data; ++i)
        bytes[i] = rand();
    for (int j = 0; j < v.m * v.stride; j += 210)
        bytes[j + 209] = 0x31;
    for (int j = 0; j < rows; ++j) {
        ids[j] = j;
        for (int k = 0; k < q.stride; k += 34)
            data[j][k + 1] = 0x30;
    }
    Tensor *weights[] = {&q, &k, &v};
    float *out[] = {a, b, c};
    grouped_projections(weights, out, x, 3, 1);
    for (int j = 0; j < 3; j++) {
        selected_rows(weights[j], x, ref, ids, weights[j]->m);
        if (memcmp(ref, out[j], weights[j]->m * sizeof(float))) return 1;
    }
    for (int i = width; i < 5 * width; i++)
        x[i] = (rand() % 255 - 127) * .013f;
    grouped_projections(weights, out, x, 3, 5);
    for (int j = 0; j < 3; j++) {
        batch_mat(weights[j], x, ref, 5);
        if (memcmp(ref, out[j], 5 * weights[j]->m * sizeof(float))) return 1;
    }
    puts("Fused attention projections passed");
    return 0;
}

// Compare grouped attention against independent scalar heads on rounded
// data, including an overwritten ring slot and non-contiguous Qwen rows.
static int check_kv(int dim, int group, bool sparse) {
    enum { width = 512, slots = 9 };
    _Float16 cache[slots * 2 * width];
    float q[4 * 256], y[4 * 256], k[width], v[width];
    int rows[] = {7, 1, 4, 0}, count = sparse ? 4 : slots;
    for (int j = 0; j < group * dim; j++) q[j] = sinf(j * .17f);
    for (int t = 0; t <= slots; t++) {
        for (int j = 0; j < width; j++) {
            k[j] = cosf(.23f * j + t);
            v[j] = sinf(.04f * j - t);
        }
        kv_store(cache, true, t % slots, width, k, v);
    }
    const _Float16 *keys = cache + width - dim;
    kv_attention(keys, width, sparse ? rows : NULL, count, q, y, dim, group);
    for (int h = 0; h < group; h++) {
        double total = 0, ref[256] = {0};
        for (int j = 0; j < count; j++) {
            const _Float16 *p = keys + 2 * width * (sparse ? rows[j] : j);
            double score = 0;
            for (int d = 0; d < dim; d++) score += q[h * dim + d] * (double)p[d];
            double w = exp(score / sqrt(dim));
            total += w;
            for (int d = 0; d < dim; d++) ref[d] += w * (double)p[width + d];
        }
        for (int d = 0; d < dim; d++)
            if (!(fabs(y[h * dim + d] - ref[d] / total) < 1e-5)) return 1;
    }
    printf("FP16 KV %d x %d passed\n", group, dim);
    return 0;
}

int main(void) {
    omp_set_num_threads(4);
    static const int bytes[24] = {[8] = 272, [12] = 144, [13] = 176, [14] = 210,
                                  [18] = 98, [21] = 110, [23] = 136};
    Byte data[544];
    float x[9 * 512], v[512], actual, batch[9];
    for (int t = 0; t < 24; t++) {
        if (!bytes[t])
            continue;
        Tensor a = {.n = 512, .m = 1, .z = 1, .stride = 2 * bytes[t], .type = t, .p = data};
        for (int trial = 0; trial < 256; trial++) {
            for (int i = 0; i < a.stride; i++)
                data[i] = rand() & 255;
            for (int j = 0; j < a.stride; j += t == 8 ? 34 : bytes[t]) {
                int b = j + (t == 14 ? 208 : 0);
                data[b + 1] = 0x30;
                if (t == 12 || t == 13)
                    data[b + 3] = 0x32;
            }
            for (int j = 0; j < 512; j++)
                x[j] = rand() % 255 - 127;
            // Exercise the extrema of the signed group sums and Q6_K
            // zero-point correction, including negative activation bytes.
            if (trial < 2)
                for (int j = 0; j < 512; j++)
                    x[j] = ((j / 32 + trial) & 1) ? -127.f : 127.f;
            x[0] = 127;
            x[256] = -127;
            unpack(&a, 0, v);
            mat(&a, x, &actual, 0);
            for (int j = 0; j < 512; j++)
                x[512 + j] = -x[j];
            // Two four-token tiles and a scalar tail. Use different inputs
            // to catch swapped lanes, repeated columns and incorrect strides.
            for (int j = 1024; j < 9 * 512; j++)
                x[j] = (rand() % 255 - 127) * .013f;
            batch_mat(&a, x, batch, 9);
            if (batch[0] != actual || batch[1] != -actual)
                return 1;
            for (int b = 2; b < 9; b++) {
                float single;
                mat(&a, x + 512 * b, &single, 0);
                if (batch[b] != single) {
                    fprintf(stderr, "type %d trial %d column %d: %.9g != %.9g\n",
                            t, trial, b, batch[b], single);
                    return 1;
                }
            }
            double expected = 0, mag = 0;
            for (int j = 0; j < 512; j++) {
                expected += x[j] * v[j];
                mag += fabs(x[j] * v[j]);
            }
            if (!isfinite(actual) || fabs(actual - expected) > 1e-6 * mag + .0001) {
                fprintf(stderr, "type %d trial %d: %.6f != %.6f\n", t, trial, actual, expected);
                return 1;
            }
        }
        printf("type %d passed\n", t);
    }
    return check_projections() || check_selected() || check_attention() ||
           check_kv(128, 4, false) || check_kv(256, 4, true) || check_kv(128, 3, false);
}
