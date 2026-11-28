/* Host audition through the same W8A8 streaming/G2P path and arena as K151.
   stdout is 22.05 kHz mono little-endian signed 16-bit PCM. */
#include "g2p.h"
#include "saanotts_stream.h"
#include "klm.h"
#include "speech_output.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    FILE *f = fopen(argv[1], "rb");
    if (!f || fseek(f, 0, SEEK_END)) return 2;
    long size = ftell(f);
    if (size <= 0 || size > 0x100000) return 2;
    rewind(f);
    void *blob = malloc(size);
    if (!blob || fread(blob, 1, size, f) != (size_t)size) return 2;
    fclose(f);
    saan_weights weights;
    if (saan_weights_open(&weights, blob, size) != SAAN_OK) return 3;
    char text[1024];
    int32_t ids[350], n = 0;
    if (klm_tts_text(argv[2], text, sizeof(text)) < 0 ||
        saan_g2p(text, strlen(text), ids, 350, &n, NULL) || n < 4) return 4;
    size_t bytes = 208 * 1024;
    void *memory = malloc(bytes);
    if (!memory) return 5;
    saan_arena arena;
    saan_stream stream;
    saan_arena_init(&arena, memory, bytes);
    if (saan_stream_init(&stream, &weights, &arena, ids, n, SAAN_S_V * STACKCHAN_SPEECH_DURATION)) return 5;
    if (stream.n_frames <= 0 || stream.n_frames > 29 * SAAN_SR / SAAN_HOP) return 5;
    size_t capacity = (size_t)stream.n_frames * SAAN_HOP;
    int16_t *pcm = malloc(capacity * sizeof(*pcm));
    if (!pcm) return 5;
    size_t used = 0;
    float chunk[SAAN_CHUNK * SAAN_HOP];
    int32_t frames, total = 0;
    do {
        if (saan_stream_pull(&stream, chunk, &frames) || frames<0 || frames>SAAN_CHUNK) return 6;
        if ((size_t)frames * SAAN_HOP > capacity - used) return 6;
        for (int j = 0; j < frames * SAAN_HOP; ++j) {
            if (!isfinite(chunk[j])) return 6;
            int16_t sample = (int16_t)lrintf(32767.f * fmaxf(-.999f, fminf(.999f, chunk[j])));
            pcm[used++] = sample;
        }
        total += frames;
    } while (frames);
    if (used != capacity) return 6;
    stackchan_clean_speech(pcm, used);
    if (fwrite(pcm, sizeof(*pcm), used, stdout) != used) return 7;
    free(pcm);
    free(memory);
    free(blob);
    return total > 0 && total == stream.n_frames ? 0 : 8;
}
