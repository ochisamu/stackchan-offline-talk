// SPDX-License-Identifier: Apache-2.0
// Run upstream v4's streaming synthesizer on a lab kana reading, at its native rate.
#include <emscripten/emscripten.h>
#include <string.h>
#include "saanotts_stream.h"
#include "g2p.h"

_Alignas(16) static unsigned char blob[654032], work[2 * 1024 * 1024];
static saan_weights weights;
static float pcm[SAAN_SR * 15];

EMSCRIPTEN_KEEPALIVE unsigned char *model(void) { return blob; }
EMSCRIPTEN_KEEPALIVE float *samples(void) { return pcm; }
EMSCRIPTEN_KEEPALIVE int init(void) {
    return saan_weights_open(&weights, blob, sizeof blob) == SAAN_OK;
}

EMSCRIPTEN_KEEPALIVE int run(const char *kana) {
    int32_t ids[350], count = 0;
    if (saan_g2p(kana, strlen(kana), ids, 350, &count, NULL) != SAAN_G2P_OK || count < 4) return 0;
    saan_arena arena;
    saan_stream stream;
    saan_arena_init(&arena, work, sizeof work);
    if (saan_stream_init(&stream, &weights, &arena, ids, count, SAAN_S_V) != SAAN_OK) return 0;
    int used = 0;
    float chunk[SAAN_CHUNK * SAAN_HOP];
    for (;;) {
        int32_t frames;
        if (saan_stream_pull(&stream, chunk, &frames) != SAAN_OK ||
            frames < 0 || frames > SAAN_CHUNK) return 0;
        if (!frames) return used;
        int n = frames * SAAN_HOP;
        if (used + n > SAAN_SR * 15) return 0;
        memcpy(pcm + used, chunk, n * sizeof(float));
        used += n;
    }
}
