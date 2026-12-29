// SPDX-License-Identifier: Apache-2.0
// Based on shunmoridev/mame-tts (Copyright 2026 shunmoridev).
// K151 changes: untied blocks, position features, duration head, W8A8
// projection for the existing 192-channel chibi-tts-esp32 decoder.
#include "layout.inc"
constexpr int md = 144;
static_assert(sizeof(Tile) >= 8 * md * sizeof(float));
static_assert(MaxTokens * md <= F * Hop && MaxTokens * 288 <= bankFloats);
static_assert(C == 192 && nBlocks == 4);
void mnorm(const float *x, float *out, int rows, const float *g = nullptr, const float *b = nullptr) {
    both([&](int c) {
        for (int i = c * rows / 2; i < (c + 1) * rows / 2; i++) {
            const float *a = x + i * md;
            float *z = out + i * md;
            float sum = 0;
            for (int j = 0; j < md; j++)
                sum += a[j] * a[j];
            float scale = 1.f / sqrtf(sum * (1.f / 144.f) + 1.2e-7f);
            if (!g)
                for (int j = 0; j < md; j++)
                    z[j] = a[j] * scale;
            else
                for (int j = 0; j < md; j++)
                    z[j] = a[j] * scale * g[j] + b[j];
        }
    });
}
void mstack(float *x, int rows) {
    float *norm = s->source[1], *conv = s->audio[1], *hidden = s->source[0];
    mnorm(x, x, rows);
    for (int l = 0; l < nBlocks; l++) {
        int dl = 1 << (l / 2);
        mnorm(x, norm, rows, fp(mEG) + md * l, fp(mEB) + md * l);
        const float *w = fp(mdw[l]);
        both([&](int c) {
            float *kernel = reinterpret_cast<float *>(local[c]);
            memcpy(kernel, w, 7 * md * sizeof(float));
            for (int i = c * rows / 2; i < (c + 1) * rows / 2; i++) {
                float *z = conv + md * i;
                float *acc = kernel + 7 * md;
                memset(acc, 0, md * sizeof(float));
                for (int a = 0; a < 7; a++) {
                    int t = i + (a - 3) * dl;
                    if (t < 0 || t >= rows)
                        continue;
                    const float *v = norm + md * t, *kw = kernel + md * a;
                    for (int j = 0; j < md; j++)
                        acc[j] += kw[j] * v[j];
                }
                memcpy(z, acc, md * sizeof(float));
            }
        });
        dense<144, Relu>(conv, hidden, rows, mma[l]);
        dense<288, Add>(hidden, x, rows, mmb[l]);
    }
    mnorm(x, x, rows);
}
int encodeMame(const char *line, int n, const int *id, int *counts) {
    // The caller mapped the encoder from the K151 voice area.
    float *x = s->wave;
    int phrase = 0;
    for (int z = 0; z < n; z++)
        if (id[z] >= 5 && id[z] <= 7)
            phrase = std::max(phrase, id[z] - 4);
    for (int i = 0; i < n; i++) {
        const int pit = hex(line[2 * i + 1]) & 3;
        for (int j = 0; j < md; j++)
            x[i * md + j] = fp(mTok)[id[i] * md + j] + fp(mPit)[pit * md + j] +
                            fp(mbegin)[std::min(i, 32) * md + j] +
                            fp(mend)[std::min(n - 1 - i, 32) * md + j] + fp(mphrase)[phrase * md + j];
    }
    mstack(x, n);
    int frames = 0;
    for (int i = 0; i < n; i++) {
        float a = fp(mBias)[0], b = fp(mBias)[1];
        for (int j = 0; j < md; j++) {
            a += x[i * md + j] * fp(mDur)[j];
            b += x[i * md + j] * fp(mDur)[md + j];
        }
        int u = id[i];
        counts[i] = (u == 1 || u == 2 || u == 4 || u >= 8 || b > 0)
                        ? std::max(1, nearest(expm1f(std::clamp(a, 0.f, 5.993961f))))
                        : 0;
        if (rate < .99f && counts[i])
            counts[i] = nearest(counts[i] / rate);
        frames += counts[i];
    }
    if (frames < 1 || frames > F)
        return 0;

    dense<144, Set>(x, s->enc, n, mMap);
    return frames;
}
