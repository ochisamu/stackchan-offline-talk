#pragma once
// Same worker as the final decode. Prefix input is borrowed until return.
void asr6_preview(const float *pcm, int samples, bool (*keep)(void *), void *context);
// Called only by the ASR worker that owns the open model.
void asr6_drop_preview();
bool asr6_warmup();
