#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
bool speech_init(void);
// The caller owns the returned mono PCM and keeps it alive until playback ends.
int16_t *speech_render(const char *text, size_t *samples, bool slow);
#ifdef __cplusplus
}
#endif
