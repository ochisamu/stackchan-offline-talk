// Build with the K151 BPE shape. Pass the model path and pipe phrases.tsv to stdin.
#include "klm.h"
#include "../main/token_draft.h"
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
    assert(klm_prefill(batch, invalid, KLM_BATCH+1) < 0);
    int used = 0;
    assert(klm_prompt(batch, invalid, 2, NULL) < 0);
    assert(klm_verify(batch, invalid, 2, &used, NULL) < 0);
    int draft[4] = {5, 6, 7, 8};
    assert(klm_verify(batch, draft, 0, &used, NULL) < 0);
    assert(klm_verify(batch, draft, KLM_BATCH+1, &used, NULL) < 0);
    assert(klm_verify(batch, draft, 4, NULL, NULL) < 0);
    // Exhaust the KV cache after a deliberately incorrect proposal. The
    // rejected KV row must be overwritten on the following single step.
    for (int i = 0; i < 94; ++i) {
        assert(klm_prefill_token(ref, 5) == 0);
        assert(klm_prefill_token(batch, 5) == 0);
    }
    for (int i = 0; i < 2; ++i) {
        float x[1024], y[1024];
        int next = klm_step(ref, 5, x);
        draft[1] = next == 6 ? 7 : 6;
        assert(next >= 0 && klm_verify(batch, draft, 4, &used, y) == next);
        assert(used == 1 && !memcmp(x, y, sizeof(x)));
    }
    assert(klm_verify(batch, draft, 4, &used, NULL) < 0);
    char line[2048];
    int cases = 0, calls = 0, hits = 0, misses = 0;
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
        int pos = 0;
        while (n - pos > KLM_BATCH) {
            assert(klm_prefill(batch, ids + pos, KLM_BATCH) == 0);
            pos += KLM_BATCH;
        }
        float x[1024], y[1024];
        int token = klm_step(ref, ids[n-1], x);
        assert(token >= 0 && klm_prompt(batch, ids + pos, n - pos, y) == token);
        assert(!memcmp(x, y, sizeof(x)));
        uint64_t previous = 2;
        for (int count = 0; count < 40 && token != 3;) {
            int draft[KLM_DRAFT_LIMIT], used = 0;
            int size = draft_tokens(previous, token, draft, 40-count, count ? NULL : klm_draft_state(batch));
            int v = klm_verify(batch, draft, size, &used, y);
            assert(used >= 1 && used <= size);
            for (int j = 0; j < used; ++j) {
                assert(draft[j] == token);
                previous = draft_push(previous, token);
                token = klm_step(ref, token, x);
            }
            assert(token >= 0 && token == v && !memcmp(x, y, sizeof(x)));
            if (used < size) {
                assert(draft[used] != token);
                ++misses;
            }
            ++calls;
            hits += used - 1;
            count += used;
        }
        ++cases;
    }
    assert(cases && hits && misses);
    printf("KLM verified %d tokens in %d calls, %d rejected suffixes\n", calls+hits, calls, misses);
    printf("KLM prefill matched for %d cases\n", cases);
    klm_close(ref);
    klm_close(batch);
    free(blob);
}
