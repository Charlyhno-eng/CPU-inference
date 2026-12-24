// Compare each vector dot product against expanded GGUF weights, with exactly
// representable integer inputs so the activation quantizer introduces no error.
#include "../native/cpu/cpu.h"
int main(void) {
    static const int bytes[24] = {[8] = 272, [12] = 144, [13] = 176, [14] = 210,
                                  [18] = 98, [21] = 110, [23] = 136};
    Byte data[544];
    float x[1024], v[512], actual, batch[2];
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
            x[0] = 127;
            x[256] = -127;
            unpack(&a, 0, v);
            mat(&a, x, &actual, 0);
            for (int j = 0; j < 512; j++)
                x[512 + j] = -x[j];
            batch_mat(&a, x, batch, 2);
            if (batch[0] != actual || batch[1] != -actual)
                return 1;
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
}
