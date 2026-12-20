#pragma once
#include <stddef.h>
#include <stdint.h>
namespace chibi {
using Progress = bool (*)(const char *);
bool synthesize(const char *text, int16_t *pcm, size_t &samples, Progress progress);
constexpr int maxFrames = 380;
constexpr int sampleRate = 24000;
} // namespace chibi
