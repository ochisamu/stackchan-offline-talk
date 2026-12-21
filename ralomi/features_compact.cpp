// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ayousanz
// Adapted for K151 from Ralomi 2f9f750bea1009a6766b93a1e03318213245a2f6.
// Store only positive filter weights. Preserve FFT and summation order.

#include "features.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "dsps_fft2r.h"

namespace ralomi {
namespace {

constexpr int kBinsHalf = kFft / 2 + 1;
float g_window[kWindow];
// Radix-2 FFT output is bit-reversed. Only the non-negative frequencies
// feed the filters, so gather those bins instead of permuting all 512.
uint16_t g_bin_offset[kBinsHalf];
// Sparse triangular filters: first non-zero FFT bin and its weights per mel bin.
int g_filter_start[kMelBins];
int g_filter_length[kMelBins];
// Every FFT bin belongs to at most two adjacent triangular filters.
float g_filter_weight[2 * kBinsHalf];
int g_offset[kMelBins];
alignas(16) float g_fft[kFft * 2];
bool g_ready = false;

double hz_to_mel(double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); }
double mel_to_hz(double mel) { return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0); }

}  // namespace

int frame_count(int samples) { return samples < kWindow ? 0 : (samples - kWindow) / kHop + 1; }

void features_init()
{
    if (g_ready) {
        return;
    }
    for (int n = 0; n < kWindow; ++n) {
        // torch.hann_window(400, periodic=True), computed in double then rounded to float
        g_window[n] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * M_PI * n / kWindow));
    }
    // build_mel_filterbank: float64 mel edges and FFT frequencies, cast to float32 at the end
    const double low = hz_to_mel(20.0);
    const double high = hz_to_mel(kSampleRate / 2.0);
    double edges[kMelBins + 2];
    for (int i = 0; i < kMelBins + 2; ++i) {
        edges[i] = mel_to_hz(low + (high - low) * i / (kMelBins + 1));
    }
    int used = 0;
    for (int m = 0; m < kMelBins; ++m) {
        g_offset[m] = used;
        g_filter_start[m] = -1;
        g_filter_length[m] = 0;
        for (int k = 0; k < kBinsHalf; ++k) {
            const double frequency = (kSampleRate / 2.0) * k / (kBinsHalf - 1);
            const double rising = (frequency - edges[m]) / (edges[m + 1] - edges[m]);
            const double falling = (edges[m + 2] - frequency) / (edges[m + 2] - edges[m + 1]);
            const double weight = std::max(0.0, std::min(rising, falling));
            if (weight > 0.0) {
                if (g_filter_start[m] < 0) {
                    g_filter_start[m] = k;
                }
                g_filter_weight[used++] = static_cast<float>(weight);
                ++g_filter_length[m];
            }
        }
    }
    static_assert((kFft & (kFft - 1)) == 0);
    for (int k = 0; k < kBinsHalf; ++k) {
        unsigned reversed = 0;
        for (int bit = 1; bit < kFft; bit <<= 1)
            reversed = 2 * reversed + ((k & bit) != 0);
        g_bin_offset[k] = 2 * reversed;
    }
    dsps_fft2r_init_fc32(nullptr, kFft);
    g_ready = true;
}

void mel_rows(const float *pcm, int frames, float *features, float *fft)
{
    float power[kBinsHalf];
    for (int f = 0; f < frames; ++f) {
        const float *frame = pcm + f * kHop;
        // Early speech may have exact zero padding before the mic starts.
        if (frame[0] == 0.f && std::all_of(frame, frame + kWindow, [](float v) { return v == 0.f; })) {
            std::fill_n(features + f * kMelBins, kMelBins, std::log(1e-10f));
            continue;
        }
        for (int n = 0; n < kWindow; ++n) {
            fft[2 * n] = frame[n] * g_window[n];
            fft[2 * n + 1] = 0.0f;
        }
        std::fill(fft + 2 * kWindow, fft + 2 * kFft, 0.f);
        dsps_fft2r_fc32(fft, kFft);
        for (int k = 0; k < kBinsHalf; ++k) {
            const auto j = g_bin_offset[k];
            power[k] = fft[j] * fft[j] + fft[j + 1] * fft[j + 1];
        }
        float *out = features + f * kMelBins;
        for (int m = 0; m < kMelBins; ++m) {
            float energy = 0.0f;
            const float *weights = g_filter_weight + g_offset[m];
            const float *bins = power + g_filter_start[m];
            for (int i = 0; i < g_filter_length[m]; ++i) {
                energy += bins[i] * weights[i];
            }
            out[m] = std::log(std::max(energy, 1e-10f));
        }
    }
}

void log_mel(const float *pcm, int samples, float *features) {
    mel_rows(pcm, frame_count(samples), features, g_fft);
}
}  // namespace ralomi
