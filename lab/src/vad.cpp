// SPDX-License-Identifier: Apache-2.0
// Same 20 ms WebRTC detector and end-of-turn rules as the room.
// Each recording owns a fresh Wasm instance. No ASR weights or filesystem.
#include "../../demo/src/utterance.hpp"
#include <emscripten.h>

static Utterance detector;
static int seen, offset;
static float low, high;

static int16_t mono[Utterance::samples];

extern "C" {
EMSCRIPTEN_KEEPALIVE int16_t* init() { return detector.init() ? mono : nullptr; }
EMSCRIPTEN_KEEPALIVE int push() {
    int16_t pair[2*Utterance::samples];
    for (int i=0; i<Utterance::samples; ++i) pair[2*i] = pair[2*i+1] = mono[i];
    ++seen;
    const bool active=detector.started();
    const auto r=detector.push(pair);
    if (r==Utterance::Result::Error) return -1;
    // Keep listening past the room's initial four-second timeout.
    if (!detector.started()) return 0;
    // The lab has no wake-word audio to calibrate against. On a cold mic,
    // WebRTC can vote for the first few frames of constant fan noise.
    // Never end a turn on a signal that stayed flat through the entire tail.
    float energy=0;
    for (auto x: mono) energy+=float(x)*x;
    if (!active) low=high=energy;
    low=std::min(low,energy);
    high=std::max(high,energy);
    if (high < 2*low || !high) {
        if (r==Utterance::Result::End || r==Utterance::Result::Limit) {
            detector=Utterance{};
            if (!detector.init()) return -1;
            offset=seen*Utterance::samples;
        }
        return 0;
    }
    return r==Utterance::Result::End || r==Utterance::Result::Limit ? 2 : 1;
}
EMSCRIPTEN_KEEPALIVE int first() { return std::max(0,offset+detector.firstSample()); }
EMSCRIPTEN_KEEPALIVE int last() { return offset+detector.endSample(); }
}
