#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
bool speech_init(void);
typedef struct SpeechStream SpeechStream;
SpeechStream *speech_open(const char *text, bool slow, size_t *total);
// Writes the next cleaned block into the caller's remaining PCM storage.
int speech_next(SpeechStream *s, int16_t *out, size_t remaining);
void speech_close(SpeechStream *s);
#ifdef __cplusplus
}
#endif
