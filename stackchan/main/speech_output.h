#pragma once

#include <stddef.h>
#include <stdint.h>

/* sanoTTS phoneme duration multiplier, on top of its Japanese calibration. */
#define STACKCHAN_SPEECH_DURATION 1.52f

/* Fixed-rate (22050 Hz) post-processing, shared by the K151 and host renderer. */
/* A block contains up to 128 new samples and the preceding unfiltered signal. */
enum { CLEAN_STEP = 128, CLEAN_HISTORY = 640 };
typedef struct {
    int16_t raw[CLEAN_HISTORY + CLEAN_STEP];
    size_t history;
    float peak_power;
} SpeechCleaner;

/* Non-final calls must contain a multiple of CLEAN_STEP samples. */
void stackchan_clean_chunk(SpeechCleaner *state, int16_t *pcm, size_t n,
                           size_t offset, size_t total);
void stackchan_clean_speech(int16_t *pcm, size_t count);
