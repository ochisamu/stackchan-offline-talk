#pragma once

#include <stddef.h>
#include <stdint.h>

/* sanoTTS phoneme duration multiplier, on top of its Japanese calibration. */
#define STACKCHAN_SPEECH_DURATION 1.52f

/* Fixed-rate (22050 Hz) post-processing, shared by the K151 and host renderer. */
void stackchan_clean_speech(int16_t *pcm, size_t count);
