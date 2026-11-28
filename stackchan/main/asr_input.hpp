#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

// Mix the two CoreS3 microphones before applying one gain to the whole turn.
// Fall back to the stronger channel if destructive interference cancels the mix.
inline void conditionForAsr(const int16_t *stereo, int count, float *audio) {
    double sums[3]{}, squares[3]{};
    for (int i = 0; i < count; ++i) {
        float left = stereo[2*i], right = stereo[2*i+1];
        float values[] = {left, right, .5f * (left + right)};
        for (int c = 0; c < 3; ++c) {
            sums[c] += values[c];
            squares[c] += double(values[c]) * values[c];
        }
    }
    double variance[3];
    for (int c = 0; c < 3; ++c)
        variance[c] = squares[c] / count - std::pow(sums[c] / count, 2);
    int louder = variance[0] >= variance[1] ? 0 : 1;
    int channel = variance[2] >= .16 * variance[louder] ? 2 : louder;
    float mean = sums[channel] / count;
    float peak = 1, loudestFrame = 1;
    for (int i = 0; i < count; i += 320) {
        const int n = std::min(320, count - i);
        double sum = 0, energy = 0;
        for (int j = i; j < i+n; ++j) {
            float x = channel == 2 ? .5f * (int(stereo[2*j]) + stereo[2*j+1]) : stereo[2*j+channel];
            x -= mean;
            audio[j] = x;
            sum += x;
            energy += double(x) * x;
            peak = std::max(peak, std::abs(x));
        }
        loudestFrame = std::max(loudestFrame, float(std::sqrt(std::max(0., energy/n - (sum/n)*(sum/n)))));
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
