#pragma once
#include <stddef.h>
#include <stdint.h>
namespace chibi {
bool verifyWeights();
using Progress = bool (*)(const char *);
bool synthesize(const char *text, int16_t *pcm, size_t &samples, Progress progress,
                const char *caption = nullptr, float speed = 1.f);
constexpr int maxFrames = 380;
constexpr int sampleRate = 24000;
} // namespace chibi
