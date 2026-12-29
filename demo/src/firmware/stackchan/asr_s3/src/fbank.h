// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"

#include <vector>

namespace chibi_asr {
namespace detail {

void build_hann_window(int window, std::vector<float> &out);
void build_mel_filters(const Config &cfg, MelFilters &out);

// Compute normalized log-mel spectrogram: samples[n_samples] -> out[T_mel, n_mels]
int compute_log_mel(const float *samples, int n_samples, int pad, const Config &cfg,
                    const float *hann_win, const MelFilters &mel_fb,
                    const float *mean, const float *std_dev,
                    float *out, int first_frame=0, int end_frame=-1);

}  // namespace detail
}  // namespace chibi_asr
