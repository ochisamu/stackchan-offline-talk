// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"

namespace chibi_asr::detail {
std::vector<int> run_kana_ctc(const Recognizer &rec, const float *enc_out, int T, bool short_clip, Timings *gate = nullptr);
}
