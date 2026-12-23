#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

// At 16 kHz the streaming student anchors gain after 940 ms, including
// virtual pre-roll. Long clips still use the loudest frame in the whole turn.
inline int asrAnchor(int samples, int pad) {
#ifdef K151_ENC_PREVIEW
    return samples <= 40000 ? 15040-pad : 0;
#else
    (void)samples;
    (void)pad;
    return 0;
#endif
}

// One complete 20 ms frame, published once while capture is still active.
// Keep separate statistics for both microphones and their unscaled sum.
struct AsrFrame {
    int64_t sum[3], square[3];
    int low[3], high[3];

    void measure(const int16_t *stereo, int n) {
        AsrFrame v{};
        for (int i = 0; i < n; ++i) {
            const int l = stereo[2*i], r = stereo[2*i+1];
            const int x[] = {l, r, l+r};
            for (int c = 0; c < 3; ++c) {
                v.sum[c] += x[c];
                v.square[c] += int64_t(x[c]) * x[c];
                if (!i || x[c] < v.low[c]) v.low[c] = x[c];
                if (!i || x[c] > v.high[c]) v.high[c] = x[c];
            }
        }
        *this = v;
    }
};

// Mix the two CoreS3 microphones before applying one gain to the whole turn.
// Fall back to the stronger channel if destructive interference cancels the mix.
// Match the separately rounded products in the ASR6 host reference.
// Fusing the DC blocker into madd.s can change later quantization bins.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
inline void conditionForAsr(const int16_t *stereo, int count, float *audio, const AsrFrame *frames = nullptr, int anchor = 0) {
    // The mic samples are integers. Sum L, R and L+R exactly and apply
    // the mixer's 1/2 gain after reduction, avoiding software FP64 per sample.
    int64_t sums[3]{}, squares[3]{};
    AsrFrame tmp;
#ifdef K151_ENC_PREVIEW
    constexpr int dcSamples = 2*16000;
    int64_t dc[3]{};
#endif
    for (int i = 0; i < count; i += 320) {
        if (!frames) tmp.measure(stereo + 2*i, std::min(320, count-i));
        const auto &v = frames ? frames[i/320] : tmp;
        for (int c = 0; c < 3; ++c) {
            sums[c] += v.sum[c];
#ifdef K151_ENC_PREVIEW
            if (i < dcSamples) dc[c] += v.sum[c];
#endif
            squares[c] += v.square[c];
        }
    }
    double variance[3], means[3];
    for (int c = 0; c < 3; ++c) {
        double scale = c==2 ? .5 : 1.;
        means[c] = sums[c]*scale/count;
        variance[c] = squares[c]*scale*scale/count - means[c]*means[c];
    }
    int louder = variance[0] >= variance[1] ? 0 : 1;
    int channel = variance[2] >= .16 * variance[louder] ? 2 : louder;
    float mean = means[channel];
#ifdef K151_ENC_PREVIEW
    // A fixed DC baseline gives identical filtered prefixes while the
    // channel and loudest frame are stable. Gain still uses the whole turn.
    if (anchor>0 && count >= 320) {
        AsrFrame first;
        first.measure(stereo,320);
        mean = first.sum[channel] * (channel == 2 ? .5f : 1.f) / 320.f;
    } else if (count > 40000) {
        // Keep the high-pass filter stable as the turn grows. A later
        // channel or gain change still invalidates every affected row.
        mean = std::round(dc[channel] * (channel == 2 ? .5f : 1.f) / dcSamples);
    }
#endif
    float peak = 1, loudestFrame = 1, earlyLevel = 0;
    for (int i = 0; i < count; i += 320) {
        const int n = std::min(320, count - i);
        if (!frames) tmp.measure(stereo + 2*i, n);
        const auto &v = frames ? frames[i/320] : tmp;
        const int64_t sum = v.sum[channel], energy = v.square[channel];
        const float scale = channel == 2 ? .5f : 1.f;
        peak = std::max({peak, std::abs(scale*v.low[channel] - mean),
                         std::abs(scale*v.high[channel] - mean)});
        // Subtracting the same DC offset does not change variance.
        double avg = double(sum)/n;
        float rms = std::sqrt(std::max(0., double(energy)/n - avg*avg));
        loudestFrame = std::max(loudestFrame, channel==2 ? .5f*rms : rms);
        if (i+n <= anchor) earlyLevel = loudestFrame;
    }
    // Anchor normal speech gain after onset. Recompute the prefix for a
    // large level jump, channel change or when the peak limiter kicks in.
    if (earlyLevel > 0 && loudestFrame <= 1.5f*earlyLevel) loudestFrame = earlyLevel;
    float gain = std::min({20.f/32768, .10f/loudestFrame, .90f/peak});
    float previous = 0, filtered = 0;
    for (int i = 0; i < count; ++i) {
        int raw = channel == 2 ? int(stereo[2*i]) + stereo[2*i+1] : stereo[2*i+channel];
        float x = (channel == 2 ? .5f*raw : float(raw)) - mean;
        filtered = x - previous + .95f * filtered;
        previous = x;
        audio[i] = std::clamp(gain * filtered, -.95f, .95f);
    }
}

// A few loud vowels at the beginning can set the gain for the entire
// utterance. Recover sustained, lower-level speech after the last loud
// syllable. Never boost an isolated impulse or a steady room-tone tail.
inline bool recoverQuietEnd(float* x, int n, int *previewLimit = nullptr) {
    constexpr int frame=320, maxFrames=180;
    const int size=n/frame;
    if (size>maxFrames || size<45 || n%frame) return false;
    float rms[maxFrames], high=0;
    for (int i=0;i<size;++i) {
        float e=0;
        for (int j=0;j<frame;++j) {
            float v=x[i*frame+j];
            e+=v*v;
        }
        rms[i]=std::sqrt(e/frame);
        high=std::max(high,rms[i]);
    }
    if (high<.04f) return false;
    int last=size-1;
    while(last>=0 && rms[last]<.32f*high) --last;
    // Only speculate on the worker's private copy. While the first
    // quiet frames are ambiguous, keep the possible gain ramp out of
    // the next chunk. The final pass always uses all samples and the
    // original thresholds, then checks the cached PCM byte for byte.
    if (last<25) return false;
    if (previewLimit && size-last>=5 && size-last<10)
        *previewLimit=(last+2)*frame;
    if (size-last<(previewLimit ? 10 : 19)) return false;
    float floor=high;
    for(int i=last+2;i+2<size;++i)
        floor=std::min(floor,std::max({rms[i],rms[i+1],rms[i+2]}));
    const float gate=std::max(.0018f,1.30f*floor);
    int soft=0,first=0,end=0;
    for(int i=last+4;i<size;++i) if (rms[i]>gate) {
        if (!soft++) first=i;
        end=i;
    }
    // Near the absolute noise gate a compact burst can be a pause
    // between vowels. Wait for sustained evidence even in a preview.
    const bool noisyPreview = previewLimit && floor>2.f*.0018f;
    if (previewLimit && !noisyPreview && size-last<28 && end-first>=7) {
        // After a clean pause the next vowel can still reset the gain.
        // Skip this wake without rolling back the previous checkpoint.
        *previewLimit=0;
        return false;
    }
    if (soft<(previewLimit ? 2 : 4) || end-first<(noisyPreview ? 2 : 7)) return false;
    const int from=(last+2)*frame;
    for (int j=from;j<n;++j) {
        float gain=1.f+std::min(2.f,float(j-from)*(1.f/frame));
        x[j]=std::clamp(x[j]*gain,-.95f,.95f);
    }
    return true;
}
