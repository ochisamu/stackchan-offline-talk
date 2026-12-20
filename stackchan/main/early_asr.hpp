#pragma once
#include "asr_input.hpp"
#include "utterance.hpp"
#include "ralomi_bridge.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include <atomic>
#include <cstdlib>

// There is only one recognizer. Start its setup while recording. A pause
// makes the retained clip immutable after 300 ms, but is not a turn boundary
// until 640 ms. Never send speculative text to the LM or speaker.
class EarlyAsr {
    SemaphoreHandle_t done = nullptr;
    TaskHandle_t task = nullptr;
    const int16_t *clip = nullptr;
    int count = 0, pad = 0, endpoint = -1;
    std::atomic<bool> cancelled{false};
    char result[1024]{};
    bool ok = false;

    static void run(void *arg) {
        auto &self = *static_cast<EarlyAsr *>(arg);
        const bool opened = ralomi_open();
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (opened && !self.cancelled.load()) self.decode();
        ralomi_close();
        xSemaphoreGive(self.done);
        vTaskDelete(nullptr);
    }

    void decode() {
        const int size = count + pad;
        auto audio = static_cast<float *>(heap_caps_malloc(size * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (!audio) return;
        std::fill_n(audio, pad, 0.f);
        conditionForAsr(clip, count, audio + pad);
        ok = ralomi_decode_open(audio, size, result, sizeof(result), [](void *context) {
            return !static_cast<EarlyAsr *>(context)->cancelled.load();
        }, this);
        free(audio);
    }

    void join(void (*poll)()) {
        if (!task) return;
        if (endpoint < 0) xTaskNotifyGive(task);
        while (xSemaphoreTake(done, pdMS_TO_TICKS(40)) != pdTRUE)
            if (poll) poll();
        task = nullptr;
        vSemaphoreDelete(done);
        done = nullptr;
        vTaskDelay(2); // Let the idle task reclaim the transient worker stack.
    }

public:
    EarlyAsr() = default;
    EarlyAsr(const EarlyAsr &) = delete;
    ~EarlyAsr() {
        cancelled.store(true);
        join(nullptr);
        if (done) vSemaphoreDelete(done);
    }

    // All accesses to the stereo buffer are to completed microphone blocks.
    // The caller keeps it alive until the worker has joined.
    void advance(const Utterance &vad, const int16_t *stereo) {
        if (!vad.started()) return;
        if (!done) {
            done = xSemaphoreCreateBinary();
            if (!done) return;
            if (xTaskCreatePinnedToCore(run, "asr", 20480, this, 1, &task, 1) != pdPASS)
                task = nullptr;
        }
        if (!task) return;
        if (endpoint >= 0) {
            if (endpoint != vad.endSample()) cancelled.store(true);
        } else if (vad.tailReady()) {
            endpoint = vad.endSample();
            count = endpoint - vad.firstSample();
            pad = vad.padSamples();
            clip = stereo + 2 * vad.firstSample();
            xTaskNotifyGive(task);
        }
    }

    const char *finish(const Utterance &vad, void (*poll)()) {
        if (endpoint != vad.endSample()) cancelled.store(true);
        join(poll);
        return ok && !cancelled.load() ? result : nullptr;
    }
};
