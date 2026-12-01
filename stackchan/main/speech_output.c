#include "speech_output.h"
#include <math.h>
#include <string.h>

enum { STEP = CLEAN_STEP, DECIM = 4, WINDOW = 96, MIN_LAG = 9, MAX_LAG = 38 };
typedef struct { int period; float mix; float gain; } VoiceFrame;

static float block_power(const int16_t *pcm, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; i += 2) {
        float x = pcm[i];
        sum += x * x;
    }
    return n ? sum / ((n + 1) / 2) : 0;
}

static float clip01(float x) { return fminf(1, fmaxf(0, x)); }

static VoiceFrame estimate(const int16_t *pcm, size_t end, float peak_power) {
    size_t n = end < STEP ? end : STEP;
    float power = block_power(pcm + end - n, n);
    // Only expand quiet sounds. Ordinary speech stays at the original level.
    float level = sqrtf(power / peak_power);
    float gain = .15f + .85f * clip01((level - .009f) / .068f);
    VoiceFrame frame = {0, 0, gain};
    if (end < (WINDOW + MAX_LAG) * DECIM || level < .045f) return frame;

    // Detect periodic speech on a smoothed, decimated signal. Fricatives and
    // transients lack a stable period and pass through without comb filtering.
    float low[WINDOW + MAX_LAG], corr[MAX_LAG + 1];
    const int16_t *start = pcm + end - (WINDOW + MAX_LAG) * DECIM;
    for (int i = 0; i < WINDOW + MAX_LAG; ++i) {
        const int16_t *s = start + DECIM * i;
        low[i] = (s[0] + s[1] + s[2] + s[3]) * .25f;
    }
    float peak = 0;
    for (int lag = MIN_LAG; lag <= MAX_LAG; ++lag) {
        float a2 = 1, b2 = 1, ab = 0;
        for (int j = MAX_LAG; j < WINDOW + MAX_LAG; ++j) {
            float a = low[j], b = low[j-lag];
            a2 += a*a; b2 += b*b; ab += a*b;
        }
        corr[lag] = ab / sqrtf(a2*b2);
        peak = fmaxf(peak, corr[lag]);
    }
    if (peak < .64f) return frame;
    int coarse = MIN_LAG;
    while (coarse < MAX_LAG && (corr[coarse] < peak-.035f ||
           corr[coarse] < corr[coarse+1])) ++coarse;
    // Refine at the output sample rate so harmonics stay in phase.
    const int16_t *now = pcm + end - (WINDOW-1)*DECIM;
    float best = -1;
    for (int lag = coarse*DECIM-3; lag <= coarse*DECIM+3; ++lag) {
        float a2 = 1, b2 = 1, ab = 0;
        for (int j = 0; j < (WINDOW-1)*DECIM; j+=2) {
            float a = now[j], b = now[j-lag];
            a2 += a*a; b2 += b*b; ab += a*b;
        }
        float score = ab / sqrtf(a2*b2);
        if (score > best) { best = score; frame.period = lag; }
    }
    frame.mix = .48f * clip01((best-.55f)/.28f);
    return frame;
}

static float periodic_component(const int16_t *pcm, size_t i, VoiceFrame f) {
    size_t lag = (size_t)f.period;
    if (f.mix == 0 || i < 2 * lag) return 0;
    float history = .65f * pcm[i - lag] + .35f * pcm[i - 2 * lag];
    return f.mix * (history - pcm[i]);
}

void stackchan_clean_chunk(SpeechCleaner *state, int16_t *pcm, size_t count,
                           size_t offset, size_t total) {
    for (size_t pos = 0; pos < count; pos += STEP) {
        size_t n = count - pos < STEP ? count - pos : STEP;
        size_t begin = state->history, end = begin + n;
        int16_t *raw = state->raw;
        memcpy(raw + begin, pcm + pos, n * sizeof(*raw));
        state->peak_power = fmaxf(fmaxf(1, state->peak_power), block_power(raw + begin, n));
        VoiceFrame left = estimate(raw, begin, state->peak_power);
        VoiceFrame right = estimate(raw, end, state->peak_power);
        for (size_t j = 0; j < n; ++j) {
            size_t i = begin + j, t = offset + pos + j;
            float u = j / (float)n;
            float a = periodic_component(raw, i, left);
            float b = periodic_component(raw, i, right);
            float gain = left.gain + u * (right.gain - left.gain);
            float v = (raw[i] + a + u * (b - a)) * gain;
            if (t < 64) v *= t / 64.f;
            if (total - t < 65) v *= (total - t - 1) / 64.f;
            pcm[pos + j] = (int16_t)lrintf(v);
        }
        state->history = end < CLEAN_HISTORY ? end : CLEAN_HISTORY;
        if (end > CLEAN_HISTORY)
            memmove(raw, raw + end - CLEAN_HISTORY, CLEAN_HISTORY * sizeof(*raw));
    }
}

void stackchan_clean_speech(int16_t *pcm, size_t count) {
    SpeechCleaner state = {0};
    if (pcm) stackchan_clean_chunk(&state, pcm, count, 0, count);
}
