#include "speech.h"
#include "speech_output.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "g2p.h"
#include "saanotts_stream.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static saan_weights weights;
static esp_partition_mmap_handle_t mapping;

bool speech_init(void) {
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x41, "tts");
    const void *blob;
    if (!part || esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &blob, &mapping) != ESP_OK)
        return false;
    if (saan_weights_open(&weights, blob, part->size) == SAAN_OK) return true;
    esp_partition_munmap(mapping);
    return false;
}

struct SpeechStream {
    saan_stream model;
    saan_arena arena;
    int32_t ids[350];
    void *work;
    float chunk[SAAN_CHUNK * SAAN_HOP];
    SpeechCleaner cleaner;
    size_t produced, total;
};

void speech_close(SpeechStream *s) {
    if (!s) return;
    free(s->work);
    free(s);
}

SpeechStream *speech_open(const char *text, bool slow, size_t *total) {
    *total = 0;
    const uint32_t external = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    SpeechStream *s = heap_caps_calloc(1, sizeof(*s), external);
    if (!s) return NULL;
    int32_t count = 0;
    if (saan_g2p(text, strlen(text), s->ids, 350, &count, NULL) != SAAN_G2P_OK || count <= 3)
        goto fail;
    const size_t bytes = 208 * 1024;
    s->work = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!s->work) s->work = heap_caps_aligned_alloc(16, bytes, external);
    if (!s->work) goto fail;
    saan_arena_init(&s->arena, s->work, bytes);
    if (saan_stream_init(&s->model, &weights, &s->arena, s->ids, count,
                         SAAN_S_V * (slow ? STACKCHAN_SPEECH_DURATION : 1.23f)) != SAAN_OK)
        goto fail;
    if (s->model.n_frames <= 0 || s->model.n_frames > 29 * SAAN_SR / SAAN_HOP) goto fail;
    *total = s->total = (size_t)s->model.n_frames * SAAN_HOP;
    return s;
fail:
    speech_close(s);
    return NULL;
}

int speech_next(SpeechStream *s, int16_t *out, size_t remaining) {
    int32_t frames = 0;
    if (saan_stream_pull(&s->model, s->chunk, &frames) != SAAN_OK ||
        frames <= 0 || frames > SAAN_CHUNK) return -1;
    size_t n = (size_t)frames * SAAN_HOP;
    if (n > remaining || n > s->total - s->produced) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(s->chunk[i])) return -1;
        float v = fmaxf(-.999f, fminf(.999f, s->chunk[i]));
        out[i] = (int16_t)lrintf(v * 32767.f);
    }
    stackchan_clean_chunk(&s->cleaner, out, n, s->produced, s->total);
    s->produced += n;
    return (int)n;
}
