#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
extern "C" {
#include "fvad.h"
}

// Per-turn endpoint detector. Positions are in 20 ms frames, with an exclusive end.
class Utterance {
public:
    static constexpr int rate = 16000, samples = rate / 50;
    static constexpr int waitFrames = 200, maxVoiceFrames = 500;
    static constexpr int silenceFrames = 32, preRollFrames = 40, tailFrames = 15, maxGraceFrames = 12;
    enum class Result { More, Silence, End, Limit, Error };

    bool init() {
        vad.reset(fvad_new());
        return vad && fvad_set_sample_rate(vad.get(), rate) == 0 && fvad_set_mode(vad.get(), 2) == 0;
    }

    // Seed the noise floor from the quietest retained pre-cue frame. A tap
    // or a consonant in one of the frames should not raise the threshold.
    void calibrate(const int16_t *stereo, int frames) {
        float quietest = 400.f;
        float peak[2] = {};
        for (int i = 0; i < frames; ++i) {
            const auto *frame = stereo + 2 * i * samples;
            const float left = channelRms(frame), right = channelRms(frame + 1);
            peak[0] = std::max(peak[0], left);
            peak[1] = std::max(peak[1], right);
            quietest = std::min(quietest, std::max(left, right));
        }
        // A disconnected or DC-only microphone contributes no speech.
        channel = std::min(peak[0], peak[1]) < .05f * std::max(peak[0], peak[1])
                  ? int(peak[1] > peak[0]) : -1;
        noise = std::clamp(quietest, 8.f, 240.f);
    }

    Result push(const int16_t *stereo, bool decoding = false) {
        int16_t mono[samples];
        float energy = 0;
        for (int i = 0; i < samples; ++i) {
            float x = channel >= 0 ? stereo[2*i+channel] : (int(stereo[2*i]) + stereo[2*i+1]) * .5f;
            float v = x - lastInput + .95f * lastOutput;
            lastInput = x; lastOutput = v;
            energy += v * v;
            v *= 3.f;
            mono[i] = static_cast<int16_t>(std::clamp(v, -32768.f, 32767.f));
        }
        level = std::sqrt(energy / samples);
        const int decision = fvad_process(vad.get(), mono, samples);
        if (decision < 0) return Result::Error;
        // Require a stronger onset, then keep softer syllables once speech starts.
        float threshold = started() ? std::max(20.f, noise * 1.5f)
                                    : std::max(std::clamp(noise * 4, 65.f, 250.f), noise * 2.35f);
        const bool voice = decision && level >= threshold;
        if (!started() && !decision) noise += .05f * (std::min(level, 2 * noise + 16.f) - noise);
        ++seen;
        votes = ((votes << 1) | unsigned(voice)) & 63U;
        if (!started() && __builtin_popcount(votes) >= 4) {
            onset = seen;
            first = std::max(0, seen - preRollFrames);
        }
        if (!started()) return seen >= waitFrames ? Result::Silence : Result::More;
        if (voice) {
            // Learn pauses within this turn only. Keep listening during work
            // already in flight, without extending the audio sent to ASR.
            const int gap = seen - lastVoice - 1;
            if (lastVoice && gap >= 12)
                grace = std::max(grace, std::min(maxGraceFrames, gap / 2));
            lastVoice = seen;
        }
        if (seen - lastVoice >= silenceFrames + (decoding ? grace : 0)) return Result::End;
        return seen - onset >= maxVoiceFrames ? Result::Limit : Result::More;
    }

    bool started() const { return onset != 0; }
    // A second microphone buffer is already in flight when a block is
    // inspected. Align the next boundary to the immutable 300 ms tail,
    // then to endpoint detection. Keep each request between 60 and 100 ms.
    int nextBlockFrames(int queuedThrough) const {
        if (!started()) return 4;
        int distance = lastVoice + tailFrames - queuedThrough;
        if (distance <= 0) distance = lastVoice + silenceFrames - queuedThrough;
        if (distance == 6) return 3;
        if (distance == 3 || distance == 5) return distance;
        return 4;
    }
    int firstSample() const { return first * samples; }
    // The causal recognizer benefits from a quiet lead-in even when the user
    // speaks immediately. Supply missing context in memory without delaying capture.
    int padSamples() const { return std::max(0, preRollFrames - onset) * samples; }
    float noiseRms() const { return noise; }
    bool tailReady() const { return started() && seen - lastVoice >= tailFrames; }
    int endSample() const { return std::min(seen, lastVoice + tailFrames) * samples; }
    int analyzedMs() const { return seen * 20; }
    float meter() const { return std::clamp((level - noise) / 900.f, 0.f, 1.f); }

private:
    static float channelRms(const int16_t *channel) {
        int64_t sum = 0, squares = 0;
        for (int i = 0; i < samples; ++i) {
            int32_t v = channel[2*i];
            sum += v;
            squares += int64_t(v) * v;
        }
        return std::sqrt(float(samples * squares - sum * sum)) / samples;
    }
    int channel = -1;
    std::unique_ptr<Fvad, decltype(&fvad_free)> vad{nullptr, &fvad_free};
    unsigned votes = 0;
    int seen = 0, onset = 0, first = 0, lastVoice = 0;
#ifdef K151_ENC_PREVIEW
    // A first pause can also be mid-sentence. Listen for up to another
    // 160 ms only while the recognizer is still working on the same tail.
    int grace = 8;
#else
    int grace = 0;
#endif
    float lastInput = 0, lastOutput = 0;
    float noise = 12.f, level = 0;
};

// The diagnostic replay follows the same block boundaries as the microphone.
// At startup two requests follow the pre-roll, then one remains in flight.
struct MicSchedule {
    static constexpr int blockFrames = 4;
    int begin = 0, end = blockFrames;
    int queued = 3 * blockFrames;
    void advance(const Utterance &vad) {
        begin = end;
        if (begin == blockFrames) {
            end = 2 * blockFrames;
            return;
        }
        end = queued;
        queued += vad.nextBlockFrames(end);
    }
};
