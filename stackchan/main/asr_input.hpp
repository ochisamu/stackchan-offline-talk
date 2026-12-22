#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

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
inline void conditionForAsr(const int16_t *stereo, int count, float *audio, const AsrFrame *frames = nullptr) {
    // The mic samples are integers. Sum L, R and L+R exactly and apply
    // the mixer's 1/2 gain after reduction, avoiding software FP64 per sample.
    int64_t sums[3]{}, squares[3]{};
    AsrFrame tmp;
    for (int i = 0; i < count; i += 320) {
        if (!frames) tmp.measure(stereo + 2*i, std::min(320, count-i));
        const auto &v = frames ? frames[i/320] : tmp;
        for (int c = 0; c < 3; ++c) {
            sums[c] += v.sum[c];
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
    float peak = 1, loudestFrame = 1;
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
    }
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
