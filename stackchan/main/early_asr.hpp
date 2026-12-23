#pragma once
#include "asr_input.hpp"
#include "asr6_preview.h"
#include "asr_edges.hpp"
#include "utterance.hpp"
#include "ralomi_bridge.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include <atomic>
#include <cstdlib>

// There is only one recognizer. A 480 ms pause makes the retained prefix
// immutable, but does not commit the turn. If speech resumes, reuse the
// loaded model, discard the old scores and recondition the entire clip.
class EarlyAsr {
    SemaphoreHandle_t done = nullptr, wake = nullptr;
    TaskHandle_t task = nullptr;
    const int16_t *clip = nullptr;
    int pad = 0;
    std::atomic<Utterance::QuietGap> gap{Utterance::QuietGap{}};
    static constexpr int maxFrames = Utterance::maxVoiceFrames + Utterance::preRollFrames;
    AsrFrame *frames = nullptr;
    std::atomic<int> measured{0};
    std::atomic<int> requested{0}, completed{0};
    std::atomic<bool> finishing{false};
#ifdef K151_ENC_PREVIEW
    std::atomic<int> runningTail{0};
#endif
    // Prefix work is coalesced. The audio buffer and frame statistics
    // below a published sample count are immutable until join().
    std::atomic<int> previewCount{0};
    int decoding = 0; // Only the worker writes this until join().
    char result[1024]{};
    bool ok = false;

    static void run(void *arg) {
        auto &self = *static_cast<EarlyAsr *>(arg);
        const bool opened = ralomi_open();
        int lastPreview=0;
        for (;;) {
            xSemaphoreTake(self.wake, portMAX_DELAY);
            // Read the final flag first: a concurrent finish() either
            // publishes its count here or leaves another wake-up pending.
            const bool final = self.finishing.load();
            const int n = self.requested.load();
            if (n > 0 && n != self.decoding) {
                self.decoding = n;
                self.ok = opened && self.decode(n);
                self.completed.store(n);
            }
            if (final) break;
            const int prefix=self.previewCount.load();
            if (opened && !n && prefix>lastPreview && !self.requested.load()) {
                lastPreview=prefix;
                self.decode(prefix,true);
            }
        }
        ralomi_close();
        xSemaphoreGive(self.done);
        vTaskDelete(nullptr);
    }

    bool decode(int count, bool preview=false) {
        const int size = count + pad;
        auto audio = static_cast<float *>(heap_caps_malloc(size * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (!audio && !preview) {
            asr6_drop_preview();
            audio = static_cast<float *>(heap_caps_malloc(size * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        }
        if (!audio) return false;
        std::fill_n(audio, pad, 0.f);
        const int anchor = asrAnchor(size, pad);
        conditionForAsr(clip, count, audio + pad, measured.load() >= count ? frames : nullptr, anchor);
        const int kept = gap.load().compact(audio + pad, count);
        // Later syllables can move the gain ramp. The recognizer verifies
        // the conditioned samples before reusing any preview rows.
        int limit = kept + pad;
        recoverQuietEnd(audio, limit, preview && limit<=40000 ? &limit : nullptr);
        const auto span = asrSpan(audio, limit);
        if (preview) {
            asr6_preview(span.data,span.samples,[](void *context) {
                auto &self=*static_cast<EarlyAsr *>(context);
                return !self.requested.load() && !self.finishing.load();
            },this);
            free(audio);
            return true;
        }
#ifdef K151_ENC_PREVIEW
        // A tail queued behind a student preview may only need the kana
        // head. Don't delay a ready short answer for a whole extra mic block.
        runningTail.store(count);
#endif
        const bool success = requested.load() == count &&
            ralomi_decode_open(span.data, span.samples, result, sizeof(result), [](void *context) {
                auto &self = *static_cast<EarlyAsr *>(context);
                return self.requested.load() == self.decoding;
            }, this);
#ifdef K151_ENC_PREVIEW
        runningTail.store(0);
#endif
        free(audio);
        return success;
    }

    void join(int count, void (*poll)()) {
        if (!task) return;
        requested.store(count);
        finishing.store(true);
        xSemaphoreGive(wake);
        while (xSemaphoreTake(done, pdMS_TO_TICKS(40)) != pdTRUE)
            if (poll) poll();
        task = nullptr;
        vSemaphoreDelete(done);
        vSemaphoreDelete(wake);
        done = wake = nullptr;
        vTaskDelay(2); // Let the idle task reclaim the transient worker stack.
    }

public:
    EarlyAsr() = default;
    EarlyAsr(const EarlyAsr &) = delete;
    ~EarlyAsr() {
        join(0, nullptr);
        free(frames);
        if (done) vSemaphoreDelete(done);
        if (wake) vSemaphoreDelete(wake);
    }

    // The start and padding are fixed at onset. Only publish completed
    // microphone blocks. The caller owns the stereo storage until join.
    void advance(const Utterance &vad, const int16_t *stereo) {
        if (!vad.started()) return;
        if (!done) {
            done = xSemaphoreCreateBinary();
            if (!done) return;
            wake = xSemaphoreCreateBinary();
            if (!wake) return;
            pad = vad.padSamples();
            clip = stereo + 2 * vad.firstSample();
            frames = static_cast<AsrFrame *>(heap_caps_malloc(maxFrames * sizeof(AsrFrame),
                                                            MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
            if (xTaskCreatePinnedToCore(run, "asr", 32768, this, 1, &task, 1) != pdPASS)
                task = nullptr;
        }
        if (!task) return;
        const int count = vad.endSample() - vad.firstSample();
        gap.store(vad.pause());
        static_assert(Utterance::samples == 320);
        if (frames && count <= maxFrames * Utterance::samples) {
            int at = measured.load();
            while (at + Utterance::samples <= count) {
                frames[at / Utterance::samples].measure(clip + 2*at, Utterance::samples);
                at += Utterance::samples;
            }
            measured.store(at);
        }
        int n = vad.tailReady() ? count : 0;
        if (requested.exchange(n) != n && n) xSemaphoreGive(wake);
        // Include pre-roll. Wait for the gain anchor to avoid redoing
        // the first chunk when the first vowel changes the gain.
        constexpr int samplesPerMs=Utterance::rate/1000;
#ifdef K151_ENC_PREVIEW
        const int step = count+pad>40000 ? 160 : 80;
        if (!n && count+pad>=940*samplesPerMs &&
            count-previewCount.load()>=step*samplesPerMs) {
#else
        if (!n && count+pad>=1200*samplesPerMs && count+pad<=2400*samplesPerMs &&
            count-previewCount.load()>=320*samplesPerMs) {
#endif
            previewCount.store(count);
            xSemaphoreGive(wake);
        }
    }

    bool decodingTail() const {
        const int n = requested.load();
#ifdef K151_ENC_PREVIEW
        return n > 0 && runningTail.load() == n;
#else
        return n > 0 && completed.load() != n;
#endif
    }

    const char *finish(const Utterance &vad, void (*poll)()) {
        const int count = vad.endSample() - vad.firstSample();
        join(count, poll);
        free(frames);
        frames = nullptr;
        return ok && decoding == count ? result : nullptr;
    }
};
