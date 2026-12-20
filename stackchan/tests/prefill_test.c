// Build with the K151 BPE shape. Pass the model path and pipe phrases.tsv to stdin.
#include "klm.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    FILE *file = fopen(argv[1], "rb");
    assert(file && fseek(file, 0, SEEK_END) == 0);
    long bytes = ftell(file);
    assert(bytes > 48);
    rewind(file);
    void *blob = aligned_alloc(16, (bytes + 15) & ~15L);
    assert(blob && fread(blob, 1, bytes, file) == (size_t)bytes);
    fclose(file);
    klm *ref = klm_open(blob, bytes), *batch = klm_open(blob, bytes);
    assert(ref && batch);
    int invalid[] = {1, -1};
    assert(klm_prefill(batch, invalid, 2) < 0);
    assert(klm_prefill(batch, invalid, 0) < 0);
    assert(klm_prefill(batch, invalid, 9) < 0);
    char line[2048];
    int cases = 0;
    assert(fgets(line, sizeof(line), stdin));
    while (fgets(line, sizeof(line), stdin)) {
        char *reading = strrchr(line, '\t');
        assert(reading);
        reading++;
        reading[strcspn(reading, "\r\n")] = 0;
        int ids[82], n = klm_encode(ref, reading, ids, 82);
        assert(n > 0);
        klm_reset(ref);
        klm_reset(batch);
        for (int i = 0; i < n - 1; ++i)
            assert(klm_step(ref, ids[i], NULL) >= 0);
        for (int i = 0; i < n - 1; i += 8)
            assert(klm_prefill(batch, ids + i, n-1-i < 8 ? n-1-i : 8) == 0);
        int token = ids[n-1];
        for (int i = 0; i < 8; ++i) {
            float x[1024], y[1024];
            int u = klm_step(ref, token, x), v = klm_step(batch, token, y);
            assert(u >= 0 && u == v && !memcmp(x, y, sizeof(x)));
            token = u;
            if (token == 3) break;
        }
        ++cases;
    }
    assert(cases);
    printf("KLM prefill matched for %d cases\n", cases);
    klm_close(ref);
    klm_close(batch);
    free(blob);
}
