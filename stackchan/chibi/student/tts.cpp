// SPDX-License-Identifier: Apache-2.0
// Modified for StackChan K151 by ochisamu, based on あいろぐ (ailog)'s
// Corvelis/chibi-tts-esp32 @ 14047c7. See NOTICE and README.md.
// Adapted from chibi-runtime crates/tts (Copyright 2026 Sakasegawa).
// Fixed small/mio graph, symmetric W8A8, bounded scratch, dual-core P4.
#include "tts.h"
#include "compute.h"
#include <atomic>
#include <cstdio>
#ifdef ESP_PLATFORM
#include "esp_timer.h"
static const int8_t *chibi_decoder;
#ifdef K151_LEXIBIT
// Use the same device arithmetic that generated the old 75,264 entries.
#include "esp_rom_crc.h"
extern "C" __attribute__((noinline,noclone)) void fadeRow(float *row,int edge,int a){
    for(int j=0;j<64;j++)row[j]=.5f-.5f*cosf(3.14159265f*(a+j)/edge);
}
extern "C" bool check_fades(){
    uint32_t crc=0;
    float row[64];
    for(int edge=64;edge<=48*64;edge+=64)
        for(int i=0;i<edge;i+=64){
            fadeRow(row,edge,i);
            crc=esp_rom_crc32_le(crc,reinterpret_cast<const uint8_t*>(row),sizeof row);
        }
    return crc==1501920743u;
}
#endif
#ifndef CHIBI_MAPPED
#include "lzma/LzmaDec.h"
#include <cstdlib>
extern "C" const uint8_t chibi_weights_end[];
#endif
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#else
#include <chrono>
#endif

namespace chibi {
namespace {
#ifndef CHIBI_MAPPED
// Optional SRAM for the active layer. Long sequences use the PSRAM scratch.
float *hot;
constexpr int HotFloats = 16 * 1024;
#endif
struct Pair {
    int w, b;
};
struct Dense {
    int w, b, scale, in, out;
};
struct Block {
    Pair norm1;
    Dense qkv, att;
    Pair norm2, dw;
    Dense expand, project;
};
#include "layout.h"
constexpr int C = 192, F = MaxFrames;
const int8_t *model;
const float *fp(int off) { return reinterpret_cast<const float *>(model + off); }
template <int length> struct alignas(128) HeadRows {
    static constexpr int capacity = length;
    int8_t q[length][48], k[length][48];
#ifdef CHIBI_MAPPED
    int8_t v[48][length];
#else
    int8_t v[3][length * 16];
#endif
    float qs[length], ks[length], vs[48];
};
using Head = HeadRows<F>;
// Only encoder, duration and distilled heads run before waveform generation.
// Reuse their scratch for the two audio streams. Nothing aliases live coefficients.
struct alignas(128) Scratch {
#ifdef K151_LEXIBIT
    // Only the encoder uses attention. Its time dimension is bounded by
    // MaxTokens (padded to 32), not the number of synthesized frames.
    union {
        struct {
            HeadRows<(MaxTokens + 31) & ~31> externalHeads[2];
            float state[MaxTokens*C], tmp[MaxTokens*256+6*C], y[MaxTokens*C];
            float enc[MaxTokens*C];
            uint16_t indices[MaxTokens][640];
        };
        float wave[F * Hop];
    };
    bool compact,packed;
    float *audio[2], *source[2], *wide;
    int16_t *pcm;
#else
    union {
        struct {
            Head externalHeads[2];
            float state[MaxTokens*C], tmp[MaxTokens*256+6*C], y[MaxTokens*C];
            float wide[F*640], enc[MaxTokens*C];
            uint16_t indices[MaxTokens][640];
        };
        struct {
            float audio[2][F * Hop];
            // Both vocoder workers have joined before PCM conversion starts.
            // A caller without its own PCM buffer can reuse the source storage.
            union {
                float source[2][F * Hop + 1024];
                int16_t pcm[F * Hop];
            };
        };
    };
#endif
#ifdef K151_LEXIBIT
    float rot[MaxTokens][48];
#else
    float rot[F][48], orig[F][48];
#endif
#ifdef K151_LEXIBIT
    float *h, *g, *pitch;
#else
    float h[F * 98], g[F * 36], pitch[F];
#endif
    uint16_t center[F],neighbor[F+6];
};
#ifdef K151_LEXIBIT
// Encoder/decoder finish before either vocoder starts. Reuse their two
// widest activations for excitation and noise, then source[0] for PCM.
constexpr int bankFloats = F * 288;
static_assert(bankFloats >= F * Hop + 1024 && bankFloats >= MaxTokens * 640);
static_assert(sizeof(Scratch) <= bankFloats * sizeof(float));
Scratch *s;
constexpr int coefficientCount = F * (98 + 36 + 1);
// Reuse one window per source, followed by independent decoder scratch.
// 60 input frames, 1 left pad, 1 lookahead, 1 pad at end.
constexpr int inputFloats=63*Hop, windowFloats=inputFloats+115*80;
constexpr int featureFrames=63;
static bool compareFull=false;
static bool initBanks(bool compact,bool packed) {
    s->compact=compact;
    auto bank = [](size_t n) {
#ifdef ESP_PLATFORM
        return static_cast<float *>(heap_caps_aligned_alloc(128, n * sizeof(float), MALLOC_CAP_SPIRAM));
#else
        return new float[n];
#endif
    };
    s->audio[0] = s->wave;
    // Within wave: alternating 60/40 frame outputs; 60 noise frames; input/history
    // windows; 63 rows of features; finally the live decoder states.
    static_assert(160*Hop + 2*windowFloats + featureFrames*135 <= F*(Hop-80));
    static_assert(MaxTokens*80 <= 90*Hop);
    s->packed=compact && packed;
    if(s->packed) {
        s->audio[1]=s->wave+100*Hop;
        s->source[0]=s->wave+160*Hop;
        s->source[1]=s->source[0]+windowFloats;
        s->h=s->source[1]+windowFloats;
    } else {
        s->audio[1] = bank(60*Hop);
        s->source[0] = bank(compact ? windowFloats : bankFloats);
        s->source[1] = bank(compact ? windowFloats : bankFloats);
        s->h = bank(compact ? featureFrames*135 : coefficientCount);
    }
    s->wide = s->source[0];
    s->pcm = reinterpret_cast<int16_t *>(s->source[0]);
    return s->source[0] && s->source[1] && s->audio[1] && s->h;
}
#endif
#ifndef K151_LEXIBIT
Scratch *s;
#endif
Result stats;
// Shared scratch in internal SRAM. Reused between the attention and projection passes.
// Size the pair for internal SRAM alongside the display and speaker.
union alignas(128) Tile {
    Complex pair[512];
    struct {
        enum { capacity = 64 };
        int8_t x[capacity / 2][C], weights[48][C];
        union {
            float values[capacity][48];
            struct { int8_t q[capacity][48], k[capacity][48]; } rotated;
        } stage;
        int8_t v[48][capacity];
        float scales[capacity], qs[capacity], ks[capacity], vs[48];
    } compact;
    struct {
        int8_t weights[10240], x[20480];
        float scales[256];
    } fc;
};
Tile *local[2];
#ifdef CHIBI_MAPPED
// Auxiliary buffers are scratch for the current invocation only.
constexpr int ExtraBytes = 128 * C;
int8_t *extra[2];
static_assert(sizeof(Tile) == 31744);
#endif
float gelus[1025];

#ifdef ESP_PLATFORM
TaskHandle_t worker;
SemaphoreHandle_t finished;
void (*execute)(void *);
void *job;
void otherCore(void *) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (!execute) {
            xSemaphoreGive(finished);
            vTaskDelete(nullptr);
            return;
        }
        execute(job);
        xSemaphoreGive(finished);
    }
}
int64_t now() { return esp_timer_get_time(); }
#else
int64_t now() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
#endif
#if defined(ESP_PLATFORM) && defined(CHIBI_MAPPED)
// Only the producer dispatches jobs. A per-lambda timestamp would make
// each type of layer sleep independently, repeatedly in the same tick.
int64_t lastYield;
#endif
template <class Fn> void both(Fn fn) {
#ifdef ESP_PLATFORM
#ifdef CHIBI_MAPPED
    // Let the idle task and the Arduino event loop run on long sentences.
#ifdef CHIBI_MAPPED
    if (now() - lastYield >= 100000) {
#else
    if (now() - lastYield >= 40000) {
#endif
        vTaskDelay(1);
        lastYield = now();
    }
#endif
    job = &fn;
    execute = [](void *p) { (*static_cast<Fn *>(p))(1); };
    xTaskNotifyGive(worker);
    fn(0);
    xSemaphoreTake(finished, portMAX_DELAY);
#else
    fn(0);
    fn(1);
#endif
}
template <class Fn> void rows(int n, Fn fn) {
    both([&](int core) {
        for (int t = core * n / 2; t < (core + 1) * n / 2; ++t)
            fn(t);
    });
}

inline float gelu(float x) {
    if (x >= 5)
        return x;
    if (x <= -5)
        return 0;
    int i = nearest(x * 100) + 512;
    return gelus[i];
}
inline float quantize(const float *x, int8_t *q, int n) {
    float p0 = 1e-8f, p1 = p0, p2 = p0, p3 = p0;
    for (int i = 0; i < n; i += 4) {
        p0 = std::max(p0, fabsf(x[i]));
        p1 = std::max(p1, fabsf(x[i + 1]));
        p2 = std::max(p2, fabsf(x[i + 2]));
        p3 = std::max(p3, fabsf(x[i + 3]));
    }
    float peak = std::max(std::max(p0, p1), std::max(p2, p3));
    float mult = 127 / peak;
#pragma GCC unroll 4
    for (int i = 0; i < n; i++)
        q[i] = nearest(x[i] * mult);
    return peak * (1.0f / 127);
}
enum Mode { Set, Add, Gelu, Relu, PackedGelu };
#ifdef CHIBI_MAPPED
#include "s3/matrix.inc"
#else
#include "p4_mac.inc"
#endif
template <int K, Mode mode> void dense(const float *x, float *y, int n, Dense d) {
    auto start = now();
#ifdef CHIBI_MAPPED
    mappedDense<K, mode>([&](int t, int8_t *row) { return quantize(x + t * K, row, K); }, y, n, d);
#else
    // Stream each matrix stripe once, sharing activation tiles between
    // cores. Quantize only once even when the sequence is short.
    constexpr int cols = (sizeof(local[0]->fc.weights) / K) & ~15;
    constexpr int rowsPerCore = std::min(256, int(sizeof(local[0]->fc.x) / K));
    const float *b = fp(d.b), *scale = fp(d.scale);
    for (int base = 0; base < n; base += 2 * rowsPerCore) {
        const int count = std::min(2 * rowsPerCore, n - base);
        both([&](int core) {
            auto &tile = local[core]->fc;
            const int first = count * core / 2, last = count * (core + 1) / 2;
            for (int t = first; t < last; t++)
                tile.scales[t - first] = quantize(x + (base + t) * K, tile.x + (t - first) * K, K);
        });
        both([&](int core) {
            const int mid = (d.out / 2 + 7) & ~15;
            const int end = core ? d.out : mid;
            auto *weights = local[core]->fc.weights;
            for (int j0 = core ? mid : 0; j0 < end; j0 += cols) {
                const int width = std::min(cols, end - j0);
                float bias[cols], gain[cols];
                memcpy(bias, b + j0, width * sizeof(float));
                memcpy(gain, scale + j0, width * sizeof(float));
                copyAligned(weights, model + d.w + j0 * K, width * K);
                for (int half = 0; half < 2; ++half) {
                    const auto &in = local[half]->fc;
                    const int first = count * half / 2, last = count * (half + 1) / 2;
                    for (int t = first; t < last; t++) {
                        auto *dst = y + (base + t) * d.out + j0;
                        const float a = in.scales[t - first];
                        const auto *input = in.x + (t - first) * K;
                        auto store = [&](int j, int v) {
#ifdef ESP_PLATFORM
                            // Preserve the P4 reference kernel's rounding order:
                            // scale the integer sum first, then fuse the bias.
                            float base = bias[j];
                            if constexpr (mode == Add)
                                base += dst[j];
                            float z = __builtin_fmaf(a * float(v), gain[j], base);
#else
                            float z = bias[j] + float(v) * (a * gain[j]);
#endif
                            if constexpr (mode == Gelu)
                                z = gelu(z);
                            if constexpr (mode == Relu)
                                z = std::max(z, 0.f);
#ifndef ESP_PLATFORM
                            if constexpr (mode == Add)
                                z += dst[j];
#endif
                            dst[j] = z;
                        };
                        int j = 0;
                        for (; j + 16 <= width; j += 16) {
                            alignas(16) int v[16];
                            mac16(input, weights + j * K, K, v);
#pragma GCC unroll 4
                            for (int k = 0; k < 16; ++k)
                                store(j + k, v[k]);
                        }
                        for (; j < width; ++j)
                            store(j, dot<K>(input, weights + j * K));
                    }
                }
            }
        });
    }
#endif
    stats.matrix += now() - start;
}

template <int N> void norm(const float *x, float *out, Pair p) {
    float sum = 0, square = 0;
#pragma GCC unroll 4
    for (int i = 0; i < N; i++) {
        sum += x[i];
        square += x[i] * x[i];
    }
    float m = sum / N;
    float k = 1 / sqrtf(std::max(0.f, square / N - m * m) + 1e-5f);
#pragma GCC unroll 4
    for (int i = 0; i < N; i++)
        out[i] = (x[i] - m) * k * fp(p.w)[i] + fp(p.b)[i];
}
void small(const float *x, float *out, Pair p, int inputs, int outputs) {
    for (int i = 0; i < outputs; i++) {
        float sum = fp(p.b)[i];
        for (int j = 0; j < inputs; j++)
            sum += x[j] * fp(p.w)[i * inputs + j];
        out[i] = sum;
    }
}
template <class Data, class Rotated> void mixHead(int h, int n, Data &a, const Rotated &qk) {
    const int padded = (n + 31) & ~31;
    float scores[F];
    alignas(16) int8_t probs[F] = {};
    for (int t = 0; t < n; t++) {
        float peak = -1e30f;
#pragma GCC unroll 2
        for (int j = 0; j < n; j++) {
            float score = dot<48>(qk.q[t], qk.k[j]) * a.ks[j] * a.qs[t];
            scores[j] = score;
            peak = std::max(peak, score);
        }
        int sum = 0;
        for (int j = 0; j < n; j++) {
            float diff = scores[j] - peak;
            int p = diff < -5.54f ? 0 : nearest(127 * fastExp(diff));
            probs[j] = p;
            sum += p;
        }
        float inv = 1.f / sum;
#ifndef CHIBI_MAPPED
        for (int i = 0; i < 48; i += 16) {
            alignas(16) int total[16];
            mac16(probs, a.v[i / 16], padded, total);
#pragma GCC unroll 4
            for (int j = 0; j < 16; ++j)
                s->y[t * C + h * 48 + i + j] = total[j] * inv * a.vs[i + j];
        }
#else
        for (int i = 0; i < 48; i++) {
            int total = 0;
            int j = 0;
            for (; j + 128 <= padded; j += 128)
                total += dot<128>(probs + j, a.v[i] + j);
            if (j + 64 <= padded) {
                total += dot<64>(probs + j, a.v[i] + j);
                j += 64;
            }
            if (j < padded)
                total += dot<32>(probs + j, a.v[i] + j);
            s->y[t * C + h * 48 + i] = total * inv * a.vs[i];
        }
#endif
    }
}
template <class Storage> void head(int h, int n, Storage &a) {
    // The last dimension of Q/K is 48. Pad the time dimension of V to 32.
    int padded = (n + 31) & ~31;
    float vpeak[48] = {};
    for (int t = 0; t < n; t++) {
        float *q = s->wide + t * 576 + h * 48;
        float *k = q + C;
        for (int i = 0; i < 48; i += 2) {
            float c = s->rot[t][i], sn = s->rot[t][i + 1];
            for (float *z : {q, k}) {
                float r = z[i] * c - z[i + 1] * sn;
                z[i + 1] = z[i] * sn + z[i + 1] * c;
                z[i] = r;
            }
        }
        a.qs[t] = quantize(q, a.q[t], 48) * (1.f / sqrtf(48.f));
        a.ks[t] = quantize(k, a.k[t], 48);
        for (int i = 0; i < 48; i++)
            vpeak[i] = std::max(vpeak[i], fabsf(k[C + i]));
    }
#ifdef CHIBI_MAPPED
    // Keep the stride across the external QKV matrix out of the inner loop.
    // Each 48-float V row is fetched in a single sequential pass.
    float factors[48];
    for (int i = 0; i < 48; ++i) {
        factors[i] = 127 / std::max(vpeak[i], 1e-8f);
        a.vs[i] = 1 / factors[i];
        memset(a.v[i] + n, 0, padded - n);
    }
    for (int t = 0; t < n; ++t) {
        const float *v = s->wide + t * 576 + h * 48 + 2 * C;
        for (int i = 0; i < 48; ++i)
            a.v[i][t] = nearest(v[i] * factors[i]);
    }
#else
    for (int i = 0; i < 48; i += 16) {
        float factors[16];
        for (int k = 0; k < 16; ++k) {
            factors[k] = 127 / std::max(vpeak[i + k], 1e-8f);
            a.vs[i + k] = 1 / factors[k];
        }
        auto dst = a.v[i / 16];
        for (int t = 0; t < n; ++t) {
            auto src = s->wide + t * 576 + h * 48 + 2 * C + i;
#pragma GCC unroll 4
            for (int k = 0; k < 16; ++k)
                dst[t * 16 + k] = nearest(src[k] * factors[k]);
        }
        memset(dst + n * 16, 0, (padded - n) * 16);
    }
#endif
    mixHead(h, n, a, a);
}
#ifdef CHIBI_MAPPED
#include "s3/attention.inc"
#endif
template <size_t Count>
void stack(int n, const Block (&blocks)[Count], Pair finalNorm, bool sparse = false) {
    auto x = s->state;
    auto y = s->y;
#ifndef CHIBI_MAPPED
    bool resident = hot && n * 2 * C <= HotFloats;
    if (resident) {
        x = hot;
        y = hot + n * C;
        memcpy(x, s->state, n * C * sizeof(float));
    }
#endif
    auto z = s->tmp + 3 * C;
    memset(s->tmp, 0, 3 * C * sizeof(float));
    memset(z + n * C, 0, 3 * C * sizeof(float));
    for (const auto &b : blocks) {
#ifdef CHIBI_MAPPED
        if (n <= local[0]->compact.capacity) {
            auto begin = now();
            compactAttention<false>(x, n, b.norm1, b.qkv);
            stats.attention += now() - begin;
        } else
#endif
        {
            rows(n, [&](int t) { norm<C>(x + t * C, y + t * C, b.norm1); });
            dense<C, Set>(y, s->wide, n, b.qkv);
            auto start = now();
            both([&](int core) {
                for (int h = core; h < 4; h += 2)
#ifdef CHIBI_MAPPED
                    head(h, n, s->externalHeads[core]);
#else
                    head(h, n, local[core]->attention);
#endif
            });
#ifndef CHIBI_MAPPED
            if (resident)
                memcpy(y, s->y, n * C * sizeof(float));
#endif
            stats.attention += now() - start;
        }
        dense<C, Add>(y, x, n, b.att);
        rows(n, [&](int t) { norm<C>(x + t * C, z + t * C, b.norm2); });
        auto convolve = [&](int t, float *out) {
            const float *a[7];
            for (int j = 0; j < 7; j++)
                a[j] = s->tmp + (sparse ? s->neighbor[s->center[t] + j] : t + j) * C;
            const float *w = fp(b.dw.w);
            for (int i = 0; i < C; i++) {
                float f = fp(b.dw.b)[i];
                for (int j = 0; j < 7; j++)
                    f += w[j * C + i] * a[j][i];
                out[i] = f;
            }
        };
#ifdef CHIBI_MAPPED
        // Quantize each convolution output before evicting it from SRAM.
        auto expansion = now();
        mappedDense<C, PackedGelu>(
            [&](int t, int8_t *q) {
                float row[C];
                convolve(t, row);
                return quantize(row, q, C);
            },
            s->wide, n, b.expand);
        stats.matrix += now() - expansion;
#else
        rows(n, [&](int t) { convolve(t, y + t * C); });
        dense<C, Gelu>(y, s->wide, n, b.expand);
#endif
#ifdef CHIBI_MAPPED
        const auto projection = now();
        mappedDense<640, Add>(
            [&](int t, int8_t *q) {
                const uint16_t *codes = geluRow(t);
                const float mult = 127 / std::max(geluPeak[0][t], geluPeak[1][t]);
                for (int i = 0; i < 640; ++i) {
                    const unsigned k = codes[i];
                    const float value = k <= 1024 ? gelus[k] : k == 1025 ? 0.f : s->wide[t * 640 + i];
                    q[i] = nearest(value * mult);
                }
                return std::max(geluPeak[0][t], geluPeak[1][t]) * (1.f / 127);
            },
            x, n, b.project);
        stats.matrix += now() - projection;
#else
        dense<640, Add>(s->wide, x, n, b.project);
#endif
    }
    rows(n, [&](int t) { norm<C>(x + t * C, s->state + t * C, finalNorm); });
}
static float rate = 1.f;
int durations(int n, const int *id, int *counts) {
    memcpy(s->enc, s->state, n * C * sizeof(float));
    // Use 3 consecutive rows as the input of each duration convolution.
    // Overlapping windows need their own per-window activation scale.
    for (int layer = 0; layer < 2; layer++) {
        const int width = layer ? 128 : C;
        auto a = s->tmp;
        memset(a, 0, width * sizeof(float));
        memcpy(a + width, layer ? s->y : s->enc, n * width * sizeof(float));
        memset(a + (n + 1) * width, 0, width * sizeof(float));
#ifdef CHIBI_MAPPED
        auto window = [&](int t, int8_t *q) { return quantize(a + t * width, q, 3 * width); };
        if (!layer)
            mappedDense<576, Gelu>(window, s->y, n, conv1);
        else
            mappedDense<384, Gelu>(window, s->y, n, conv2);
#else
        for (int i = 0; i < n; i++)
            memcpy(s->wide + i * 3 * width, a + i * width, 3 * width * sizeof(float));
        if (!layer)
            dense<576, Gelu>(s->wide, s->y, n, conv1);
        else
            dense<384, Gelu>(s->wide, s->y, n, conv2);
#endif
        for (int i = 0; i < n; i++)
            norm<128>(s->y + i * 128, s->y + i * 128, layer ? duration_norm2 : duration_norm1);
    }
    int frames = 0;
    for (int i = 0; i < n; i++) {
        float d[2];
        small(s->y + i * 128, d, duration_out, 128, 2);
        bool keep = id[i] == 1 || id[i] == 2 || id[i] == 4 || id[i] >= 8 || d[1] > 0;
        counts[i] = keep ? std::max(1, nearest(expm1f(std::clamp(d[0], 0.f, 5.993961f)))) : 0;
        if (rate < .99f && counts[i]) counts[i] = nearest(counts[i] / rate);
        frames += counts[i];
    }
    return frames;
}
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL

#endif
int hex(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return -1;
}
} // namespace

// Build voice-independent FFT and oscillator tables once at startup.
// Allocating them before the first temporary arena prevents PSRAM fragmentation.
#ifdef K151_LEXIBIT
// The distilled path only rotates encoder tokens. The acoustic decoder
// never indexes the frame-sized rotation bank from the Full model.
using RotationRow = float[48];
static RotationRow *fixedRotation;
static void makeRotation(RotationRow *rows) {
    for (int i = 0; i < 48; i += 2) {
        const float omega = powf(10000.f, -i / 48.f);
        for (int t = 0; t < MaxTokens; ++t) {
            const float theta = t * omega;
            rows[t][i] = cosf(theta);
            rows[t][i + 1] = sinf(theta);
        }
    }
}
#endif
extern "C" void student_prepare(){
    static bool prepared = false;
    if (prepared) return;
    synthInit();
#ifdef K151_LEXIBIT
    for (int i = 0; i < 1025; i++) {
        float x = (i - 512) * .01f;
        gelus[i] = .5f * x * (1 + erff(x * .70710678f));
    }
#ifdef ESP_PLATFORM
    fixedRotation = nullptr;
#else
    static RotationRow cache[MaxTokens];
    fixedRotation = cache;
#endif
    if (fixedRotation) makeRotation(fixedRotation);
#endif
    prepared=true;
}
bool canPulseStream();
static bool initVoice(const void *weights,bool compact,bool packed=false) {
#ifdef ESP_PLATFORM
#ifdef CHIBI_MAPPED
    const auto p = weights;
#else
    auto p = heap_caps_aligned_alloc(128, modelBytes, MALLOC_CAP_SPIRAM);
#endif
    s = (Scratch *)heap_caps_aligned_alloc(128, sizeof(Scratch), MALLOC_CAP_SPIRAM);
    if (!s) return false;
#ifdef K151_LEXIBIT
    if (!initBanks(compact,packed)) return false;
#endif
    if (!p) return false;

    finished = xSemaphoreCreateBinary();
    if (!finished ||
        xTaskCreatePinnedToCore(otherCore, "tts_worker", 14336, nullptr, 5, &worker, 1) != pdPASS)
        return false;
#else
#ifndef CHIBI_MAPPED
    auto p = new int8_t[modelBytes];
#endif
    s = new Scratch;
#ifdef K151_LEXIBIT
    if (!initBanks(compact,packed)) return false;
#endif
#endif
#ifdef K151_LEXIBIT
    s->g = s->h + (compact?featureFrames:F) * 98;
    s->pitch = s->g + (compact?featureFrames:F) * 36;
#endif
    for (auto &tile : local) {
#ifdef ESP_PLATFORM
        tile = static_cast<Tile *>(
            heap_caps_aligned_alloc(128, sizeof(Tile), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        if (!tile)
            return false;
#else
        tile = new Tile;
#endif
    }
#ifdef CHIBI_MAPPED
    for (auto &ptr : extra) {
        ptr = nullptr;
    }
    model = static_cast<const int8_t *>(weights);
    if (!model)
        return false;
#else
    auto src = static_cast<const uint8_t *>(weights);
    auto dst = static_cast<int8_t *>(p);
#ifdef ESP_PLATFORM
    // Independent 256 KiB blocks decode straight into the final PSRAM buffer.
    const ISzAlloc alloc{[](ISzAllocPtr, size_t n) { return std::malloc(n); },
                         [](ISzAllocPtr, void *ptr) { std::free(ptr); }};
    for (int pos = 0; pos < modelBytes; pos += 262144) {
        if (src + 4 > chibi_weights_end)
            return false;
        uint32_t bytes;
        memcpy(&bytes, src, sizeof(bytes));
        src += sizeof(bytes);
        if (bytes < 13 || bytes > size_t(chibi_weights_end - src))
            return false;
        const SizeT expected = std::min(262144, modelBytes - pos);
        SizeT size = expected, packed = bytes - 13;
        ELzmaStatus status;
        int code = LzmaDecode(reinterpret_cast<Byte *>(dst + pos), &size, src + 13, &packed, src, 5,
                              LZMA_FINISH_END, &status, &alloc);
        if (code != SZ_OK || status != LZMA_STATUS_FINISHED_WITH_MARK || size != expected)
            return false;
        src += bytes;
        vTaskDelay(1);
    }
    if (src != chibi_weights_end)
        return false;
#else
    int pos = 0;
    for (auto &range : compressed) {
        int off = range[0], size = range[1];
        memcpy(dst + pos, src, off - pos);
        src += off - pos;
        for (int j = 0; j < size; j += 8) {
            unsigned a = src[0] | src[1] << 8 | src[2] << 16;
            unsigned b = (src[2] >> 4) | (src[3] << 4) | (src[4] << 12);
            for (int i = 0; i < 4; i++) {
                dst[off + j + i] = int((a >> (5 * i)) & 31) - 15;
                dst[off + j + 4 + i] = int((b >> (5 * i)) & 31) - 15;
            }
            src += 5;
        }
        pos = off + size;
    }
    memcpy(dst + pos, src, modelBytes - pos);
#endif
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL
#ifdef ESP_PLATFORM
    hot = static_cast<float *>(
        heap_caps_aligned_alloc(128, HotFloats * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    packedDecoder = static_cast<int8_t *>(heap_caps_aligned_alloc(128, after(f0Out), MALLOC_CAP_SPIRAM));
#else
    hot = new float[HotFloats];
    packedDecoder = new int8_t[after(f0Out)];
#endif
    if (!packedDecoder)
        return false;
    memcpy(packedDecoder, chibi_decoder, after(f0Out));
    for (auto d : {hqProject, hqA, hqB, hqC, hqPredict, f0Project, f0A, f0B, f0Out})
        stripe(packedDecoder, d);
#endif
    for (auto d : {conv1, conv2, harmonic, noise})
        stripe(dst, d);
    auto packStack = [&](const auto &layers) {
        for (const auto &l : layers)
            for (auto d : {l.qkv, l.att, l.expand, l.project})
                stripe(dst, d);
    };
    packStack(encoder);
    packStack(prosody_stack);
    packStack(acoustic_stack);
    model = dst;
#endif
#ifdef K151_LEXIBIT
    student_prepare();
#else
    for (int i = 0; i < 1025; i++) {
        float x = (i - 512) * .01f;
        gelus[i] = .5f * x * (1 + erff(x * .70710678f));
    }
    for (int t = 0; t < F; t++)
        for (int i = 0; i < 48; i += 2) {
            float theta = t * powf(10000.f, -i / 48.f);
            s->rot[t][i] = cosf(theta);
            s->rot[t][i + 1] = sinf(theta);
        }
    memcpy(s->orig, s->rot, sizeof s->rot);
#endif
    student_prepare();

    return true;
}

bool init(const void *weights){return initVoice(weights,false);}
#include "kome.inc"
bool canPulseStream();
using ReadyFn = bool (*)(void*,size_t,size_t);
void fillInput(int,int,int,int,const float*,float*,float&,int,int);
void voiceWindow(int,const float*,const float*,float*,int,int,float*,int,int,int);
void noiseTile(int,const float*,const float*,float*,int,int,float*,int,int,int);
int streamFrames = 20;
static Result render(const char *line, bool fast, bool distilled, int16_t *callerPcm, int callerCapacity, ReadyFn emit=nullptr, void *ctx=nullptr) {
    if (!distilled) return {};
    if (distilled && !CHIBI_DISTILL) return {};
    fast = false;
    auto start = now();
    stats = {};
    if (!line || strncmp(line, "S ", 2))
        return {};
    line += 2;
    size_t len = strlen(line);
    if (len < 6 || len % 2 || len > 2 * MaxTokens)
        return {};
    int n = len / 2;
    int id[MaxTokens], counts[MaxTokens];
#ifndef K151_LEXIBIT
    int owner[F];
#endif
    bool phone = false;
    for (int t = 0; t < n; t++) {
        int hi = hex(line[2 * t]), lo = hex(line[2 * t + 1]);
        if (hi < 0 || lo < 0)
            return {};
        int v = hi * 16 + lo;
        id[t] = v >> 2;
        if (id[t] >= 53 || !id[t] || (id[t] == 1) != (t == 0) || (id[t] == 2) != (t == n - 1))
            return {};
        phone |= id[t] >= 8;
    }
    if (!phone)
        return {};
#ifndef K151_LEXIBIT
    memcpy(s->rot, s->orig, n * sizeof s->rot[0]);
#endif
    int frames=kencode<76>(line,n,id,counts);
    if (frames < 1 || frames > F)
        return {};
#ifdef CHIBI_TEACHER
    memcpy(teacherCounts, counts, n * sizeof(int));
#endif
    auto encoded = now();
    const int outputFrames = frames;
    int reduced[MaxTokens];
    int64_t predicted;
#ifdef K151_LEXIBIT
    KStream pipeline;
    const bool online=!compareFull && canPulseStream();
    if(online) pipeline.start(n,counts,frames,predicted);
    else kdecode<76>(n,counts,frames,predicted);
#else
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL
    if (distilled)
        decode(n, id, counts, reduced, frames, predicted);
    else
#endif
    {
        int at = 0, src = 0;
        for (int t = 0; t < n; t++) {
            int k = counts[t];
            for (int j = 0; j < k; j++, at++) {
                int pos = src + j;
                float r = (j + .5f) / k;
                float in[] = {r, 1 - r, log1pf(float(k)) * .25f};
                auto x = s->state + at * C;
                small(in, x, frame_position, 3, C);
                for (int i = 0; i < C; i++)
                    x[i] += s->enc[t * C + i] + fp(frame_voices)[C + i];
                owner[at] = id[t];
                s->center[at] = pos;
                memcpy(s->rot[at], s->orig[pos], sizeof s->rot[0]);
            }
            src += k;
        }
        for (int i = 0; i < 3; i++)
            s->neighbor[i] = s->neighbor[outputFrames + 3 + i] = 0;
        frames = at;
        stack(frames, prosody_stack, prosody_stack_norm);
        rows(frames, [&](int t) {
            float p[3], out[C];
            float *x = s->state + t * C;
            small(x, p, prosody_head, C, 3);
            s->pitch[t] = std::clamp(200 * expf(p[0]), 50.f, 1100.f);
            p[0] = std::clamp(p[0], -2.f, 1.8f);
            p[1] = (p[1] > 0 || (owner[t] >= 8 && owner[t] <= 12)) ? 1.f : 0.f;
            p[2] = std::clamp(p[2], -4.5f, 3.f);
            small(p, out, prosody_projection, 3, C);
            for (int i = 0; i < C; i++)
                x[i] += out[i];
        });
        predicted = now();
        // FAST retains the original FULL pitch contour.
        // Retain both boundaries of every phone and never decimate across them.
        if (fast) {
            int dst = 0, src = 0;
            for (int t = 0; t < n; ++t) {
                int k = counts[t];
                int m = id[t] < 8 ? std::min(k, 5) : std::min(k, std::max(4, (k + 1) / 2));
                reduced[t] = m;
                for (int j = 0; j < m; ++j, ++dst) {
                    int pos = src + (m == 1 ? 0 : (j * (k - 1) + (m - 1) / 2) / (m - 1));
                    s->center[dst] = pos;
                    if (dst != pos) {
                        memcpy(s->state + dst * C, s->state + pos * C, C * sizeof(float));
                        memcpy(s->rot[dst], s->orig[pos], sizeof s->rot[0]);
                    }
                }
                // Seven taps always cover +/-3 original frames, even in a pause.
                for (int j = 0; j < k; j++)
                    s->neighbor[src + j + 3] =
                        dst - m + (k < 2 ? 0 : (j * (m - 1) + (k - 1) / 2) / (k - 1)) + 3;
                src += k;
            }
            for (int i = 0; i < 3; i++)
                s->neighbor[i] = s->neighbor[outputFrames + 3 + i] = 0;
            frames = dst;
        }
        stack(frames, acoustic_stack, acoustic_stack_norm, fast);
        dense<C, Set>(s->state, s->h, frames, harmonic);
        dense<C, Set>(s->state, s->g, frames, noise);
    }
#endif
    if (fast) {
        // Expand in reverse so each frame can be interpolated in place.
        int src = frames, dst = outputFrames;
        for (int t = n - 1; t >= 0; t--) {
            int k = counts[t], m = reduced[t];
            src -= m;
            dst -= k;
            for (int j = k - 1; j >= 0; j--) {
                float r = k < 2 ? 0.f : float(j * (m - 1)) / (k - 1);
                int lo = src + int(r), hi = std::min(lo + 1, src + m - 1);
                float f = r - int(r);
                auto interp = [&](float *a, int width) {
                    for (int i = 0; i < width; i++)
                        a[(dst + j) * width + i] = a[lo * width + i] * (1 - f) + a[hi * width + i] * f;
                };
                interp(s->h, 98);
                interp(s->g, 36);
                if (distilled)
                    interp(s->pitch, 1);
            }
        }
        frames = outputFrames;
    }
#if defined(CHIBI_TEACHER) && defined(FULL_TEACHER)
    // Training targets are the FULL network's outputs before the vocoder.
    stats.samples = frames * Hop;
    return stats;
#endif
    auto features = now();
    const int samples = frames * Hop;
    if (callerPcm && samples > callerCapacity) return {};
    auto *pcm = callerPcm ? callerPcm : s->pcm;
    const bool streaming = callerPcm && emit && streamFrames > 0;
    float *wave = s->audio[0];
    const float *pending=wave;
    float runningPeak = .99f, previousGain = 0;
    int committed = 0;
    // Keep the original excitation phase, noise seed and global FFT boundaries.
    float phase=0.f;
    for (int base=0, previous=0; base<frames;) {
        const int count = !base && streaming ? std::min(60,streamFrames+30) : 40;
        const int endFrame = std::min(frames,base+count);
        const int begin = base*Hop, end = endFrame*Hop;
        const int firstSample=s->packed?begin:0;
        if(online){
            auto tic=now();
            pipeline.slide(base);
            pipeline.ensure(endFrame);
            features+=now()-tic;
        }
        // Each source has just one producer. Start filtering as soon as
        // its FFT overlap is complete. The other worker may then steal tiles.
        std::atomic<int> next[2]{{endFrame},{endFrame}};
        both([&](int core) {
            fillInput(core,frames,base,endFrame,s->pitch,s->source[core],phase,
                      s->compact?base-previous:0,pipeline.origin);
            next[core].store(base,std::memory_order_release);
            float *tile = reinterpret_cast<float*>(local[core]);
            for (;;) {
                int voice=next[0].load(std::memory_order_acquire);
                int noise=next[1].load(std::memory_order_acquire);
                if(voice>=endFrame && noise>=endFrame) break;
                int kind=voice<=noise ? 0:1;
                int at=next[kind].fetch_add(10,std::memory_order_relaxed);
                if(at>=endFrame) continue;
                int to=std::min(endFrame,at+10);
                if(kind) noiseTile(frames,s->g,s->source[1],s->audio[1],at,to,tile,base,s->compact?base:0,pipeline.origin);
                else voiceWindow(frames,s->h,s->source[0],wave,at,to,tile,firstSample/Hop,s->compact?base:0,pipeline.origin);
            }
        });
        float peaks[2];
        both([&](int core) {
            float peak = .99f;
#ifdef ESP_PLATFORM
            float row[64];
            int cachedEdge=0, cachedOffset=-1;
#endif
            for (int i=begin+core*(end-begin)/2; i<begin+(core+1)*(end-begin)/2; ++i) {
                float v = wave[i-firstSample] + s->audio[1][i-begin];
                int edge = i < counts[0] * 128 ? counts[0] * 64 : counts[n - 1] * 64;
                int pos = i < counts[0] * 128 ? i : samples - i;
                if (pos < 2 * edge) {
                    if (pos <= edge) v = 0.f;
    #if defined(K151_LEXIBIT) && defined(ESP_PLATFORM)
                    else if (edge <= 48 * 64) {
                        int offset=(pos-edge)&~63;
                        if(edge!=cachedEdge || offset!=cachedOffset){
                            fadeRow(row,edge,offset);
                            cachedEdge=edge;cachedOffset=offset;
                        }
                        v*=row[(pos-edge)&63];
                    }
    #endif
                    else v *= .5f - .5f * cosf(3.14159265f * (pos - edge) / edge);
                }
                wave[i-firstSample] = v;
                peak = std::max(peak, fabsf(v));
            }
            peaks[core] = peak;
        });
        runningPeak = std::max(runningPeak,std::max(peaks[0],peaks[1]));
        // Keep 30 frames private. If a louder peak follows, ease the gain
        // down inside that guard. The speaker owns all earlier PCM.
        const int ready = end == samples ? end : (streaming ? end - 30*Hop : 0);
        if (ready > committed) {
            const float gain = 32438.f / runningPeak;
            int first = committed;
            if (previousGain > gain) {
                const float step = (gain-previousGain)/(begin-committed);
                for (; first<begin; ++first)
                    pcm[first] = nearest(pending[first-committed]*(previousGain+step*(first-committed)));
            }
            both([&](int core) {
                int i=first+core*(ready-first)/2;
                const int last=first+(core+1)*(ready-first)/2;
                if(s->packed)
                    for(;i<std::min(begin,last);++i) pcm[i]=nearest(pending[i-committed]*gain);
                for(;i<last;++i) pcm[i]=nearest(wave[i-firstSample]*gain);
            });
            previousGain = gain;
            // Uncommitted tail stays in place until both workers finish
            // converting it on the next iteration. No readback from PCM.
            pending=wave+(ready-firstSample);
            if(s->packed) wave=wave==s->wave?s->wave+60*Hop:s->wave;
            committed = ready;
            if (streaming && ready < samples && !emit(ctx,ready,samples)) return {};
        }
        previous=base;
        base = endFrame;
    }
    // The StackChan player derives mouth movement from the final PCM.
    if (!callerPcm) {
        // Align the mouth to the original token durations, even in FAST mode.
        int frame = 0;
        for (int t = 0; t < n; ++t) {
            const int vowel = id[t] >= 8 && id[t] < 18 ? (id[t] - 8) % 5 : -1;
            for (int j = 0; j < counts[t]; ++j, ++frame) {
                int amplitude = 0;
                for (int i = 0; i < Hop; i += 4)
                    amplitude += std::abs(int(s->pcm[frame * Hop + i]));
                amplitude /= Hop / 4;
                if (amplitude < 260 || id[t] < 8 || id[t] == 35 || id[t] == 36 || id[t] == 28)
                    stats.mouth[frame] = 0;
                else if (vowel >= 0)
                    stats.mouth[frame] = 6 + 2 * vowel + (amplitude > 3500);
                else
                    stats.mouth[frame] = std::min(3, 1 + amplitude / 1500);
            }
        }
    }
    stats.pcm = pcm;
    stats.samples = samples;
    auto end = now();
    stats.elapsed = end - start;
    stats.encoder = encoded - start;
    stats.prosody = predicted - encoded;
    stats.acoustic = features - predicted;
    stats.vocoder = end - features;
    return stats;
}

Result speak(const char *line, bool fast, bool distilled) {
    return render(line, fast, distilled, nullptr, 0);
}
} // namespace chibi

#ifdef CHIBI_YOMI
#include "yomi.inc"
#endif

// StackChan K151 adapter. Release both SRAM tiles and PSRAM before the mic restarts.
namespace chibi {
static void finishTurn() {
#ifdef ESP_PLATFORM
    if (worker) {
        execute = nullptr;
        xTaskNotifyGive(worker);
        xSemaphoreTake(finished, portMAX_DELAY);
        worker = nullptr;
    }
    if (finished) { vSemaphoreDelete(finished); finished = nullptr; }
    for (auto &tile : local) { free(tile); tile = nullptr; }
    for (auto &buf : extra) { free(buf); buf = nullptr; }
#ifdef K151_LEXIBIT
    if (s) {
        if(!s->packed) {
            free(s->audio[1]);
            free(s->source[0]);
            free(s->source[1]);
            free(s->h);
        }
    }
#endif
    free(s); s = nullptr;
#else
    for (auto &tile : local) { delete tile; tile = nullptr; }
#ifdef K151_LEXIBIT
    if (s) {
        if(!s->packed) {
            delete[] s->audio[1];
            delete[] s->source[0];
            delete[] s->source[1];
            delete[] s->h;
        }
    }
#endif
    delete s; s = nullptr;
#endif
}
#ifdef K151_LEXIBIT
static int setup;
extern "C" void student_stats(int *us) {
    us[0]=setup;
    us[1]=stats.encoder;
    us[2]=stats.prosody;
    us[3]=stats.acoustic;
    us[4]=stats.vocoder;
}
#endif
extern "C" int student_render(const int8_t *encoderWeights, const int8_t *studentWeights,
                             const char *phones, float speed, int16_t *out, int capacity, ReadyFn emit, void *ctx) {
#ifdef ESP_PLATFORM
    chibi_decoder = studentWeights;
#else
    (void)studentWeights;
#endif
    rate = speed;
    struct Release { ~Release() { finishTurn(); } } release;
#ifdef K151_LEXIBIT
    auto stamp=now();
#endif
    if (!initVoice(encoderWeights,out && !compareFull && canPulseStream(),emit && streamFrames>0)) return -1;
#ifdef K151_LEXIBIT
    setup=int(now()-stamp);
#endif
    memset(s->state,0,sizeof(s->state));
    auto result = render(phones, true, true, out, capacity, emit, ctx);
    if (result.samples <= 0 || result.samples > capacity) return -2;
    if (out != result.pcm) memcpy(out, result.pcm, result.samples * sizeof(int16_t));
    return result.samples;
}
}
