#include "speech_output.h"
#include <math.h>

enum { STEP = 128, DECIM = 4, WINDOW = 96, MIN_LAG = 9, MAX_LAG = 38 };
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

void stackchan_clean_speech(int16_t *pcm, size_t count) {
    if (!pcm || !count) return;
    float peak_power = 1;
    for (size_t pos = 0; pos < count; pos += STEP) {
        size_t n = count - pos < STEP ? count - pos : STEP;
        peak_power = fmaxf(peak_power, block_power(pcm + pos, n));
    }
    // Work backwards: each delayed sample and each analysis window still
    // contains the original PCM. No second recording buffer is needed.
    VoiceFrame right = estimate(pcm, count, peak_power);
    size_t end = count;
    while (end) {
        size_t begin = ((end - 1) / STEP) * STEP;
        VoiceFrame left = estimate(pcm, begin, peak_power);
        size_t n = end - begin;
        for (size_t i = end; i-- > begin;) {
            float u = (i-begin)/(float)n;
            float x = pcm[i];
            float a = periodic_component(pcm, i, left);
            float b = periodic_component(pcm, i, right);
            float gain = left.gain + u*(right.gain-left.gain);
            float v = (x + a + u*(b-a)) * gain;
            // Short edge fades avoid an impulse when DMA starts or stops.
            if (i < 64) v *= i/64.f;
            if (count-i < 65) v *= (count-i-1)/64.f;
            pcm[i] = (int16_t)lrintf(v);
        }
        end = begin;
        right = left;
    }
}
