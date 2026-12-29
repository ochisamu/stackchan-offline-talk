#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vector>
#include "student/limits.hpp"
namespace chibi {
bool verifyWeights();
#ifdef ESP_PLATFORM
enum class Kernel { Full, Block, Mixed };
// Request a single progress callback at the first checkpoint at or after
// the playback deadline, independent of the usual UI polling interval.
void requestProgressAt(int64_t us);
void setKernel(Kernel value);
const char *kernelName();
#endif
using Progress = bool (*)(const char *);
// "ready" and "total" count samples. The last callback has ready == total.
// PCM up to "ready" is immutable until the caller releases the buffer.
using Stream = bool (*)(void *context, size_t ready, size_t total);
// An empty tail requests a split at the first verified sentence pause.
// The caller may resume it once, without recomputing the accent of either part.
struct SentenceTail {
    std::vector<int> ids, pitch;
    bool acousticReady = false;
    int frames = 0; // Populated before the first post-duration progress callback.
    void push(int id, int level = 0) {
        ids.push_back(id);
        pitch.push_back(level);
    }
};

bool synthesize(const char *text, int16_t *pcm, size_t &samples, Progress progress,
                const char *caption = nullptr, float speed = 1.f, Stream stream = nullptr, void *context = nullptr,
                SentenceTail *tail = nullptr);
#ifdef K151_LEXIBIT
constexpr int maxFrames = speechFrames;
#else
constexpr int maxFrames = 380;
#endif
constexpr int sampleRate = 24000;
} // namespace chibi
