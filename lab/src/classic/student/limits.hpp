#pragma once
// The flash noise table is shared by both voices. The vocoder can continue
// its deterministic sequence past the table without shipping more weights.
namespace chibi {
constexpr int noiseFrames = 384;
#ifdef K151_LEXIBIT
constexpr int speechFrames = 576;
#else
constexpr int speechFrames = noiseFrames;
#endif
}
