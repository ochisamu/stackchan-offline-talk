#include "speech.h"
#include "speech_output.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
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

int16_t *speech_render(const char *text, size_t *samples, bool slow) {
    *samples = 0;
    int32_t ids[350], count = 0;
    if (saan_g2p(text, strlen(text), ids, 350, &count, NULL) != SAAN_G2P_OK || count <= 3)
        return NULL;
    const size_t arena_bytes = 208 * 1024;
    const uint32_t external = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    void *work = heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!work) work = heap_caps_aligned_alloc(16, arena_bytes, external);
    float *chunk = heap_caps_malloc(SAAN_CHUNK * SAAN_HOP * sizeof(float), external);
    int16_t *pcm = NULL;
    bool complete = false;
    if (!work || !chunk) goto done;
    saan_arena arena;
    saan_stream stream;
    saan_arena_init(&arena, work, arena_bytes);
    if (saan_stream_init(&stream, &weights, &arena, ids, count, SAAN_S_V * (slow ? STACKCHAN_SPEECH_DURATION : 1.23f)) != SAAN_OK)
        goto done;
    if (stream.n_frames <= 0 || stream.n_frames > 29 * SAAN_SR / SAAN_HOP) goto done;
    size_t capacity = (size_t)stream.n_frames * SAAN_HOP;
    pcm = heap_caps_malloc(capacity * sizeof(*pcm), external);
    if (!pcm) goto done;
    size_t used = 0;
    while (true) {
        int32_t frames = 0;
        if (saan_stream_pull(&stream, chunk, &frames) != SAAN_OK || frames < 0 || frames > SAAN_CHUNK)
            break;
        if (!frames) {
            complete = used == capacity;
            if (complete) *samples = used;
            break;
        }
        size_t n = frames * SAAN_HOP;
        if (n > capacity - used) break;
        for (size_t i = 0; i < n; ++i) {
            if (!isfinite(chunk[i])) goto done;
            float v = fmaxf(-0.999f, fminf(0.999f, chunk[i]));
            pcm[used++] = (int16_t)lrintf(v * 32767.0f);
        }
        vTaskDelay(1);
    }
done:
    free(chunk);
    free(work);
    if (!complete) { free(pcm); return NULL; }
    stackchan_clean_speech(pcm, *samples);
    return pcm;
}
