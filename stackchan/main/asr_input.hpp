#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

// Mix the two CoreS3 microphones before applying one gain to the whole turn.
// Fall back to the stronger channel if destructive interference cancels the mix.
inline void conditionForAsr(const int16_t *stereo, int count, float *audio) {
    // The mic samples are integers. Sum L, R and L+R exactly and apply
    // the mixer's 1/2 gain after reduction, avoiding software FP64 per sample.
    int64_t sums[3]{}, squares[3]{};
    for (int i = 0; i < count; ++i) {
        int32_t left = stereo[2*i], right = stereo[2*i+1];
        int32_t values[] = {left, right, left+right};
        for (int c = 0; c < 3; ++c) {
            sums[c] += values[c];
            squares[c] += int64_t(values[c])*values[c];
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
        int64_t sum = 0, energy = 0;
        for (int j = i; j < i+n; ++j) {
            int raw = channel == 2 ? int(stereo[2*j]) + stereo[2*j+1] : stereo[2*j+channel];
            float x = (channel == 2 ? .5f*raw : float(raw)) - mean;
            audio[j] = x;
            sum += raw;
            energy += int64_t(raw) * raw;
            peak = std::max(peak, std::abs(x));
        }
        // Subtracting the same DC offset does not change variance.
        double avg = double(sum)/n;
        float rms = std::sqrt(std::max(0., double(energy)/n - avg*avg));
        loudestFrame = std::max(loudestFrame, channel==2 ? .5f*rms : rms);
    }
    float gain = std::min({20.f/32768, .10f/loudestFrame, .90f/peak});
    float previous = 0, filtered = 0;
    for (int i = 0; i < count; ++i) {
        float x = audio[i];
        filtered = x - previous + .95f * filtered;
        previous = x;
        audio[i] = std::clamp(gain * filtered, -.95f, .95f);
    }
}
