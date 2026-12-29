#pragma once
#include <stdbool.h>
#include <stddef.h>
bool lm_bridge_reply(const char *question, char *answer, size_t capacity, void (*send)(const char *));
bool lm_bridge_reply_progress(const char *question, char *answer, size_t capacity, void (*send)(const char *), void (*progress)(void));
// Optional: keep one validated model for a single sequential caller.
bool lm_bridge_preload(void);
// K151 only. Sequential calls on one resident model.
void lm_bridge_forget(void);
bool lm_bridge_chat(const char *question, char *answer, size_t capacity, void (*send)(const char *), void (*progress)(void));

bool lm_flash_attach(void);
