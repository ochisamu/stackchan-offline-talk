// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"
#include "nn_ops.h"

namespace chibi_asr::detail {
#ifdef ASR6_TEST_ENCODER
bool check_kana_ranking();
#endif
// Owned by one recognize() call, never reused across a resumed VAD turn.
struct ShortScores {
    AlignedBuf<float> student;
    int gap = 0;
    bool review = false;
};
std::vector<int> run_kana_ctc(const Recognizer &rec, const float *enc_out, int T, bool short_clip, Timings *gate = nullptr, ShortScores *scores = nullptr);
}
