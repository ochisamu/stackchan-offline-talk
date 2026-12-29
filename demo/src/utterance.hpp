// SPDX-License-Identifier: Apache-2.0
// StackChan browser port. Adapted endpoint detection with transient rejection and a variable room noise floor.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <cstring>
extern "C" {
#include "fvad.h"
}

// Per-turn endpoint detector. Positions are in 20 ms frames, with an exclusive end.
class Utterance {
public:
    static constexpr int rate = 16000, samples = rate / 50;
    static constexpr int waitFrames = 200, maxVoiceFrames = 500;
    static constexpr int silenceFrames = 54, preRollFrames = 40, maxGraceFrames = 12;
#ifdef K151_ASR12
    // Start speculative full-context decoding after 280 ms of quiet.
    // Keep listening through the original deadline. A new voice frame
    // invalidates this result and includes the entire intervening pause.
    static constexpr int tailFrames = 14;
#else
    static constexpr int tailFrames = 24;
#endif
    // The first few syllables may be followed by a hesitation. Keep the
    // candidate decode, but don't let worker scheduling commit it early.
    static constexpr int shortVoiceFrames = 45;
#ifdef K151_ASR12
    // Preserve the full speculative ASR tail and allow a short fragment
    // to lead into a second word after a 1.3 s hesitation.
    static constexpr int shortSilenceFrames = 70;
#else
    static constexpr int shortSilenceFrames = 64;
#endif
    struct QuietGap {
        uint16_t after = 0, remove = 0;  // 20 ms frames relative to firstSample()
        int compact(float *audio, int count) const {
            const int end = int(after)*samples, cut = int(remove)*samples;
            if (!cut || count < end) return count;  // Preview predates resumption.
            std::memmove(audio + end - cut, audio + end, (count-end)*sizeof(float));
            return count - cut;
        }
    };
    QuietGap pause() const { return gapToTrim; }

    enum class Result { More, Silence, End, Limit, Error };

    void releaseDetector() { vad.reset(); }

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
        // Track a new stationary background independently of onset.
        // A 160 ms level plateau can also be fan noise or hum. A low
        // crossing rate alone does not imply continuing speech.
        if(onset && !checking){
            sum+=level;
            squares+=level*level;
            if(++steady==8){
                float mean=sum*(1.f/8);
                if(squares*(1.f/8)<mean*mean*1.020f)bed=mean;
                sum=squares=0;steady=0;
            }
            if(level<bed*.65f)bed*=.85f;
        }
        // Require a stronger onset, then keep softer syllables once speech starts.
        float threshold = onset ? std::max(18.f, noise * 1.22f)
                                    : std::max(std::clamp(noise * 4, 65.f, 250.f), noise * 2.35f);
#ifdef K151_ASR12
        // In a noisy room a positive WebRTC vote can persist long after
        // speech. Require contrast with the pre-speech floor, bounded
        // by the level actually reached by several speech frames.
        if (onset && !checking && floorAtStart >= noisyRoom) {
            if (level >= threshold && decision)
                speech += .14f * (std::min(level, speech * 2.f) - speech);
            contrast = std::max(contrast, speech);
            threshold = std::max(threshold, std::min(contrast * .18f, floorAtStart * 2.45f));
        }
#endif
        // Recover from an elevated calibration (tap, handling, breath).
        // A level-only vote may bridge a soft consonant, but may never
        // sustain a turn indefinitely after WebRTC has stopped voting.
        if (!onset && (!decision || level < noise)) {
            const float rate = level < noise*.72f ? .30f : .05f;
            noise += rate * (std::min(level, 2*noise + 16.f) - noise);
        } else if (onset && level < noise) {
            noise += .16f * (std::max(8.f, level) - noise);
        }
        if(onset)threshold=std::max(threshold,bed*1.46f);
        bool detected = decision && level >= threshold;
#ifdef K151_ASR12
        // A short tap should not restart the entire endpoint timer.
        // Keep all audio while waiting for confirmation, even at the deadline.
        bool isolated=onset && seen-lastVoice>=6;
        if(detected && isolated){
            if(seen-tentative>2)run=0;
            tentative=seen;
            detected=++run>=4;
        }else if(!isolated)run=0;
#endif
        if(detected)lastDetection=seen+1;
        const bool voice=detected || (onset && !checking && seen-lastDetection<6 &&
                                level>std::max(threshold,std::max(40.f,noise*1.7f)));
        ++seen;
        votes = ((votes << 1) | unsigned(voice)) & 63U;
        if (checking) {
            // A step from digital silence to steady room tone can trigger
            // WebRTC for just a few frames. Preserve the original onset
            // unless the level stays flat after VAD has gone quiet.
            if (level < .72f*checking || level > 1.32f*checking) {
                checking = 0;
            } else if (seen - onset >= 12) {
                if (votes == 0) {
                    noise = checking;
                    first = onset = lastVoice = 0;
                }
                checking = 0;
            }
        }
        if (!onset && __builtin_popcount(votes) >= 4) {
            if (noise < 16.f && level < 125.f && seen+12 < waitFrames) checking = level;
#ifdef K151_ASR12
            floorAtStart = noise;
            contrast = speech = std::min(level, noise * 4.f);
#endif
            onset = seen;
            first = std::max(0, seen - preRollFrames);
        }
        if (!onset) return seen >= waitFrames ? Result::Silence : Result::More;
        // Compact only the middle of one flat, noise-floor pause in
        // the private ASR buffer. Preserve 40 ms on either side and
        // wait for speech to return before publishing the cut.
        if (!gapToTrim.remove && !checking) {
            if (level <= std::max(12.f, noise*1.35f)) {
                quietHigh = quiet ? std::max(quietHigh,level) : level;
                quietLow = quiet ? std::min(quietLow,level) : level;
                ++quiet;
            } else {
                if (quiet >= 15 && seen-quiet > onset &&
                    quietHigh <= std::max(14.f,quietLow*1.52f))
                    candidate = {uint16_t(seen-1-first-2), uint16_t(quiet-4)};
                quiet = 0;
                if (detected && candidate.remove) gapToTrim = candidate;
            }
        }
        if (voice) {
            // Learn pauses within this turn only. Keep listening during work
            // already in flight, without extending the audio sent to ASR.
            const int gap = seen - lastVoice - 1;
            if (lastVoice && gap >= 12)
                grace = std::max(grace, std::min(maxGraceFrames, gap / 2));
            lastVoice = seen;
        }
        const int deadline = shortOpening() ? shortSilenceFrames :
                             silenceFrames + (decoding ? grace : 0);
#ifdef K151_ASR12
        // A possible restart right at the deadline gets three more frames.
        if (seen - tentative <= 3 && seen - onset < maxVoiceFrames) return Result::More;
#endif
        if (seen - lastVoice >= deadline + (noise > 55.f ? 4 : 0)) return Result::End;
        return seen - onset >= maxVoiceFrames ? Result::Limit : Result::More;
    }

    bool started() const { return onset != 0 && !checking; }
    // A second microphone buffer is already in flight when a block is
    // inspected. Align the next boundary to the end of the ASR tail,
    // then to endpoint detection. Keep each request between 60 and 100 ms.
    int nextBlockFrames(int queuedThrough) const {
        if (!started()) return 4;
        int distance = lastVoice + tailFrames - queuedThrough;
        if (distance <= 0) distance = lastVoice + (shortOpening() ? shortSilenceFrames : silenceFrames) - queuedThrough;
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
    int remainingSeconds() const {
        return started() ? std::max(0, maxVoiceFrames - (seen - onset) + 49) / 50 : 0;
    }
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
    bool shortOpening() const { return lastVoice - onset <= shortVoiceFrames; }
    QuietGap candidate{}, gapToTrim{};
    int quiet = 0, lastDetection = 0;
    float quietHigh = 0, quietLow = 0;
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
    int steady = 0;
    float sum=0, squares=0, bed=0;
    int run=0;
#ifdef K151_ASR12
    static constexpr float noisyRoom = 110.f;
    int tentative = -3;
    float floorAtStart = 0, contrast = 0, speech = 0;
#endif
    float checking = 0.f;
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
