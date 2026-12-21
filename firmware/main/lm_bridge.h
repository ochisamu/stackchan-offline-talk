#pragma once
#include <stdbool.h>
#include <stddef.h>
bool lm_bridge_reply(const char *question, char *answer, size_t capacity, void (*send)(const char *));
bool lm_bridge_reply_progress(const char *question, char *answer, size_t capacity, void (*send)(const char *), void (*progress)(void));
// Optional: keep one validated model for a single sequential caller.
bool lm_bridge_preload(void);
