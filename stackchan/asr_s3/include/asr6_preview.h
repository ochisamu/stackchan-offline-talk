#pragma once
// Same worker as the final decode. Prefix input is borrowed until return.
void asr6_preview(const float *pcm, int samples, bool (*keep)(void *), void *context);
