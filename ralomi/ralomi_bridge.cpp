// Ralomi streaming adapter for RLCD4.2.
// Recognizer state/quantization/CTC adapted from ayousanz Ralomi main.cpp,
// revision 2f9f750bea1009a6766b93a1e03318213245a2f6.
// Copyright 2026 ayousanz (upstream portions), RLCD adapter contributors.
// SPDX-License-Identifier: Apache-2.0
#include "ralomi_bridge.h"
#include "features.h"
#ifdef STACKCHAN_MORA_BEAM
#include "mora_beam.hpp"
#include "stream_plan.hpp"
#endif
#include "dl_model_base.hpp"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
const char *const vocabulary[] = {
#include "vocabulary.inc"
};
struct State {
    dl::TensorBase *input, *output;
    std::vector<uint8_t> saved;
};
std::unique_ptr<dl::Model> model;
std::vector<State> states;
dl::TensorBase *features, *logits;
#ifdef STACKCHAN_MORA_BEAM
std::unique_ptr<ralomi::StreamPlan> plan;
float *mel = nullptr;
#else
float mel[100 * 40];
#endif
std::string text;
#ifdef STACKCHAN_MORA_BEAM
MoraBeam beam;
static_assert(sizeof(vocabulary)/sizeof(vocabulary[0]) == mora_prior::size);
#else
int previous;
#endif
int64_t elapsed;

template<typename T> void quantize(int frames) {
    T *data = features->get_element_ptr<T>();
    std::fill(data, data + features->get_size(), 0);
    float scale = std::ldexp(1.0f, -features->get_exponent());
    for (int i = 0; i < frames * 40; ++i) data[i] = dl::quantize<T>(mel[i], scale);
}
template<typename T> bool decode(int steps, const T *data) {
    const int count = logits->shape.back();
    for (int t = 0; t < steps; ++t) {
        const T *row = data + t * count;
#ifdef STACKCHAN_MORA_BEAM
        beam.step(row, count, std::ldexp(1.f, logits->get_exponent()));
#else
        int best = std::max_element(row, row + count) - row;
        if (best != previous && best > 1) {
            if (text.size() + std::strlen(vocabulary[best]) >= 1024) return false;
            text += vocabulary[best];
        }
        previous = best; // CTC continuity includes blanks across chunk boundaries.
#endif
    }
    return true;
}
}
extern "C" void ralomi_close(void) {
    states.clear();
    states.shrink_to_fit();
#ifdef STACKCHAN_MORA_BEAM
    plan.reset();
#endif
    model.reset();
    features = logits = nullptr;
#ifdef STACKCHAN_MORA_BEAM
    // Release per-turn strings too. A small live allocation in the middle
    // of the old decoder heap can prevent a contiguous TTS scratch block.
    free(mel);
    mel = nullptr;
    beam = MoraBeam{};
    std::string{}.swap(text);
#endif
}
extern "C" bool ralomi_open(void) {
    ralomi_close();
    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, static_cast<esp_partition_subtype_t>(0x40), "stt");
    if (!part || part->size < 4334768) return false;
    // Hash validation is performed before flashing. Never load the old CTC blob.
    char magic[8];
    if (esp_partition_read(part, 0, magic, sizeof(magic)) != ESP_OK ||
        std::memcmp(magic, "EDL2", 4)) return false;
    // Allocate the persistent FFT tables before the transient model.
    ralomi::features_init();
#ifdef STACKCHAN_MORA_BEAM
    mel = static_cast<float *>(heap_caps_malloc(100 * 40 * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!mel) return false;
    // With quad PSRAM the extra copy costs more than reading the aligned
    // weights directly from flash. Leave RAM available for the resident LM.
    model.reset(new dl::Model("stt", fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 0,
                              dl::MEMORY_MANAGER_GREEDY, nullptr, false));
#else
    model.reset(new dl::Model("stt", fbs::MODEL_LOCATION_IN_FLASH_PARTITION));
#endif
    const auto &inputs = model->get_inputs();
    const auto &outputs = model->get_outputs();
    if (!inputs.count("log_mel_features") || !outputs.count("logits")) {
        ralomi_close(); return false;
    }
    features = inputs.at("log_mel_features");
    logits = outputs.at("logits");
    if (features->shape != std::vector<int>({1,100,40}) ||
        features->get_dtype() != dl::DATA_TYPE_INT16 ||
        logits->get_dtype() != dl::DATA_TYPE_INT16 ||
        logits->shape.back() != int(sizeof(vocabulary)/sizeof(vocabulary[0]))) {
        ralomi_close(); return false;
    }
    for (auto &[name, tensor] : inputs) {
        if (name.rfind("state_", 0)) continue;
        if (!outputs.count("next_" + name)) { ralomi_close(); return false; }
        auto *next = outputs.at("next_" + name);
        if (next->get_size() != tensor->get_size() ||
            next->get_dtype() != tensor->get_dtype() ||
            next->get_exponent() != tensor->get_exponent()) {
            ralomi_close(); return false;
        }
        states.push_back({tensor, next,
            std::vector<uint8_t>(tensor->get_size() * tensor->get_dtype_bytes(), 0)});
    }
    if (states.size() != 8) { ralomi_close(); return false; }
    text.clear();
#ifdef STACKCHAN_MORA_BEAM
    beam.reset();
    plan = std::make_unique<ralomi::StreamPlan>();
    if (!plan->prepare(*model)) plan.reset(); // Stock ESP-DL if SRAM is fragmented.
#else
    previous = -1;
#endif
    elapsed = 0;
    return true;
}
static bool feed(const float *pcm, int samples, bool final) {
    if (!model || !pcm) return false;
    const int frames = ralomi::frame_count(samples);
    if (frames < 1 || frames > 100) return false;
    if (final && frames < 4) return true; // No complete CTC step.
    ralomi::log_mel(pcm, samples, mel);
    quantize<int16_t>(frames);
    for (auto &s : states)
        std::memcpy(s.input->get_element_ptr(), s.saved.data(), s.saved.size());
    const int64_t start = esp_timer_get_time();
#ifdef STACKCHAN_MORA_BEAM
    // The encoder is causal. Only the final chunk can discard padded rows:
    // earlier chunks must compute the complete next_state for the next feed.
    if (plan) plan->run(*model, final ? frames / 4 : 25);
    else model->run();
#else
    model->run();
#endif
    elapsed += esp_timer_get_time() - start;
    const bool ok = decode<int16_t>(frames / 4, logits->get_element_ptr<int16_t>());
    if (!final) {
        // Read outputs before touching inputs: the ESP-DL planner aliases tensors.
        for (auto &s : states)
            std::memcpy(s.saved.data(), s.output->get_element_ptr(), s.saved.size());
    }
    vTaskDelay(1); // Long serial test clips must also let the idle task run.
    return ok;
}
extern "C" bool ralomi_feed(const float *pcm, int samples) {
    return feed(pcm, samples, false);
}
extern "C" bool ralomi_finish(char *out, size_t capacity, long long *run_us) {
    if (run_us) *run_us = elapsed;
    if (!out || !capacity) return false;
    out[0] = 0;
#ifdef STACKCHAN_MORA_BEAM
    text.clear();
    for (unsigned char id : beam.best()) text += vocabulary[id];
    if (!hasSpokenMora(text.c_str())) return false;
#endif
    if (text.empty() || text.size() >= capacity) return false;
    std::memcpy(out, text.c_str(), text.size() + 1);
    return true;
}
extern "C" bool ralomi_transcribe(const float *pcm, int samples, char *out, size_t capacity) {
    return ralomi_transcribe_progress(pcm,samples,out,capacity,nullptr);
}
extern "C" bool ralomi_transcribe_progress(const float *pcm, int samples, char *out, size_t capacity, void (*progress)(void)) {
    if (out && capacity) out[0] = 0;
    if (!pcm || samples < 880 || samples > 240000 || !ralomi_open()) return false;
    using Callback = void (*)();
    const bool ok = ralomi_decode_open(pcm, samples, out, capacity, [](void *ctx) {
        auto fn = *static_cast<Callback *>(ctx);
        if (fn) fn();
        return true;
    }, &progress);
    ralomi_close();
    return ok;
}
extern "C" bool ralomi_decode_open(const float *pcm, int samples, char *out, size_t capacity,
                                    bool (*keep_going)(void *), void *context) {
    if (!pcm || samples < 880 || samples > 240000 || !model) return false;
    // A pause may have started a speculative pass. No output from that
    // prefix is valid after the whole-utterance level and endpoint change.
    for (auto &state : states) std::fill(state.saved.begin(), state.saved.end(), 0);
    elapsed = 0;
    text.clear();
#ifdef STACKCHAN_MORA_BEAM
    // Count the retained context and tail too. A complete clip has a
    // known length, whereas the streaming feed keeps the general prior.
    beam.reset(samples <= 4 * ralomi::kSampleRate);
#else
    previous = -1;
#endif
    bool ok = true;
    const int total = ralomi::frame_count(samples);
#ifdef STACKCHAN_MORA_BEAM
    // Only widen the last few passes if that removes a weight sweep.
    // An allocation failure leaves the standard path untouched.
    auto tail = ralomi::planTail(total / 4);
    if (tail.windows && plan && plan->reserveWindow()) {
        int pos = 0;
        for (int i = 0; i < tail.prefix; ++i) {
            if (!feed(pcm + pos * 4 * ralomi::kHop, 99 * ralomi::kHop + ralomi::kWindow, false)) return false;
            pos += 25;
            if (keep_going && !keep_going(context)) return false;
        }
        for (auto &state : states)
            std::memcpy(state.input->get_element_ptr(), state.saved.data(), state.saved.size());
        const float scale = std::ldexp(1.0f, -features->get_exponent());
        while (tail.windows) {
            const int steps = tail.next(total / 4 - pos);
            // Keep the original 100-frame FFT workspace and hop. Each
            // completed group of four mel frames supplies one CTC step.
            for (int j = 0; j < steps; j += 25) {
                const int count = std::min(25, steps - j) * 4;
                ralomi::log_mel(pcm + (pos + j) * 4 * ralomi::kHop,
                                (count - 1) * ralomi::kHop + ralomi::kWindow, mel);
                auto *dst = plan->input() + j * 160;
                for (int i = 0; i < count * 40; ++i)
                    dst[i] = dl::quantize<int16_t>(mel[i], scale);
            }
            const int64_t start = esp_timer_get_time();
            auto *scores = plan->runWindow(*model, steps);
            elapsed += esp_timer_get_time() - start;
            if (!decode<int16_t>(steps, scores)) return false;
            pos += steps;
            --tail.windows;
            vTaskDelay(1);
            if (keep_going && !keep_going(context)) return false;
        }
        return ralomi_finish(out, capacity, nullptr);
    }
#endif
    for (int frame = 0; frame < total && ok; frame += 100) {
        int count = std::min(100, total - frame);
        ok = feed(pcm + frame * 160, (count - 1) * 160 + 400, frame + count == total);
        if (keep_going && !keep_going(context)) return false;
    }
    return ok && ralomi_finish(out, capacity, nullptr);
}
