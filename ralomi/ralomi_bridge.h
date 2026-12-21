#pragma once
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
bool ralomi_open(void);
bool ralomi_feed(const float *pcm, int samples);
// Decode an independent clip. Restarting discards previous scores and history. Caller closes.
bool ralomi_decode_open(const float *pcm, int samples, char *out, size_t capacity,
                        bool (*keep_going)(void *), void *context);
bool ralomi_finish(char *text, size_t capacity, long long *run_us);
void ralomi_close(void);
bool ralomi_transcribe_progress(const float *pcm, int samples, char *text, size_t capacity, void (*progress)(void));
bool ralomi_transcribe(const float *pcm, int samples, char *text, size_t capacity);
#ifdef __cplusplus
}
#endif
