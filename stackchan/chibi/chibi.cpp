// K151 short-utterance port of Simulacra chibi-runtime (Apache-2.0).
// Q3 block reader, bounded buffers and native ESP32-S3 inference.
#include "chibi.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#ifdef ESP_PLATFORM
#include "dsps_dotprod.h"
#include "dsps_fft2r.h"
#include "esp_heap_caps.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "spi_flash_mmap.h"
#else
#include <fstream>
#include <zlib.h>
#endif

namespace chibi {
using namespace std;
using Vec = vector<float>;
struct Tensor {
    const char *name;
    int region, offset, width, rows, type;
    void row(int index, float *out) const;
};
struct Region {
    unsigned address, size, crc;
};
#include "chibi_layout.inc"

// RoPE factors are independent of the spoken text and the layer.
#ifdef ESP_PLATFORM
static float *phaseTable;
static int computed;
#endif
static const uint8_t *data[std::size(regions)];
static Progress notify;
static bool cancelled;
static bool checkpoint(const char *stage = nullptr) {
#ifdef ESP_PLATFORM
    static int64_t next;
    auto now = esp_timer_get_time();
    if (!stage && now < next)
        return cancelled;
    next = now + 80000;

    vTaskDelay(1);
#endif
    if (!cancelled && notify && !notify(stage))
        cancelled = true;
    return cancelled;
}

struct Mapping {
#ifdef ESP_PLATFORM
    spi_flash_mmap_handle_t handles[std::size(regions)]{};
    int mapped = 0;
    ~Mapping() {
        while (mapped)
            spi_flash_munmap(handles[--mapped]);
    }
#else
    vector<uint8_t> files[std::size(regions)];
#endif
    bool open() {
#ifdef ESP_PLATFORM
        // These flash regions are immutable until the next boot.
        static bool verified = false;
#endif
        for (size_t i = 0; i < std::size(regions); ++i) {
            auto r = regions[i];
#ifdef ESP_PLATFORM
            const void *ptr;
            unsigned pad = r.address & 65535;
            if (spi_flash_mmap(r.address - pad, r.size + pad, SPI_FLASH_MMAP_DATA, &ptr, &handles[i]) !=
                ESP_OK)
                return false;
            ++mapped;
            data[i] = static_cast<const uint8_t *>(ptr) + pad;
            if (verified)
                continue;
            auto sum = esp_rom_crc32_le(0, data[i], r.size);
#else
            char file[32];
            snprintf(file, sizeof file, "%x.bin", r.address);
            files[i].resize(r.size);
            if (!ifstream(file, ios::binary).read((char *)files[i].data(), r.size))
                return false;
            data[i] = files[i].data();
            auto sum = crc32(0, data[i], r.size);
#endif
            if (sum != r.crc)
                return false;
        }
#ifdef ESP_PLATFORM
        verified = true;
#endif
        return true;
    }
};

bool verifyWeights() {
    Mapping map;
    return map.open();
}

static float half(const uint8_t *p) {
    unsigned bits = p[0] | (unsigned(p[1]) << 8);
    int exp = (bits >> 10) & 31;
    unsigned magnitude = bits & 1023;
    float f;
    if (exp) {
        unsigned word = ((exp + 112u) << 23) | (magnitude << 13);
        memcpy(&f, &word, 4);
    } else
        f = magnitude * 0x1p-24f;
    return bits & 32768 ? -f : f;
}
void Tensor::row(int index, float *out) const {
    const uint8_t *base = data[region] + offset;
    if (type == 32) {
        memcpy(out, base + index * width * 4, width * 4);
        return;
    }
    if (type == 4) {
        auto p = base + index * (width / 32) * 20;
        for (int i = 0; i < width; i += 32, p += 20) {
            float scale = half(p), bias = half(p + 2);
            for (int j = 0; j < 16; ++j) {
                int v = p[4 + j];
                out[i + j] = bias + scale * (v & 15);
                out[i + j + 16] = bias + scale * (v >> 4);
            }
        }
        return;
    }
    if (!type) {
        base += 2 * index * width;
        for (int i = 0; i < width; ++i)
            out[i] = half(base + i * 2);
        return;
    }
    float a = half(base), b = half(base + 2);
    float da = (half(base + 4) - a) / 255.f, db = (half(base + 6) - b) / 255.f;
    const uint8_t *p = base + 8 + index * (width / 32) * 14;
    for (int i = 0; i < width; i += 32, p += 14) {
        float scale = a + da * p[0], bias = b + db * p[1];
        for (int k = 0; k < 4; ++k) {
            auto q = p + 2 + k * 3;
            unsigned x = q[0] | (q[1] << 8) | (q[2] << 16);
            for (int j = 0; j < 8; ++j, x >>= 3)
                out[i + k * 8 + j] = bias + scale * (x & 7);
        }
    }
}
static Tensor tensor(const string &name) {
    for (auto &t : tensors)
        if (name == t.name)
            return t;
    printf("missing %s\n", name.c_str());
    abort();
}
static void add(Vec &x, const Vec &y) {
    for (size_t i = 0; i < x.size(); ++i)
        x[i] += y[i];
}
static Vec embeddings(const string &name, const vector<int> &ids) {
    auto t = tensor(name + ".weight");
    Vec x(ids.size() * t.width);
    for (size_t i = 0; i < ids.size(); ++i)
        t.row(ids[i], x.data() + i * t.width);
    return x;
}
static void position(Vec &x, const string &name, int d, int period) {
    auto t = tensor(name + ".weight");
    Vec v(d);
    for (size_t i = 0; i < x.size(); i += d) {
        t.row((i / d) % period, v.data());
        for (int j = 0; j < d; ++j)
            x[i + j] += v[j];
    }
}
#ifdef ESP_PLATFORM
// The currently active utterance owns this scratch buffer. Never keep it
// across playback, and do not hold scratch across nested linear() calls.
static void *arena;
static size_t arenaBytes;
struct Scratch {
    Scratch() {
        for (size_t bytes : {96u * 1024, 80u * 1024, 48u * 1024, 24u * 1024}) {
            arena = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
            if (arena) {
                arenaBytes = bytes;
                break;
            }
        }
    }
    ~Scratch() {
        free(arena);
        arena = nullptr;
        arenaBytes = 0;
    }
};
// Two ranges per job. Only the main task calls the display, power and
// cancellation hooks. Join before returning or reusing the scratch buffer.
class Worker {
    SemaphoreHandle_t joined = xSemaphoreCreateBinary();
    TaskHandle_t task = nullptr;
    void (*invoke)(void *) = nullptr;
    void *context = nullptr;

    static void run(void *arg) {
        auto &self = *static_cast<Worker *>(arg);
        for (;;) {
            ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
            auto fn = self.invoke;
            if (fn)
                fn(self.context);
            xSemaphoreGive(self.joined);
            if (!fn)
                break;
        }
        vTaskDelete(nullptr);
    }

  public:
    Worker() {
        if (joined && xTaskCreatePinnedToCore(run, "chibi_aux", 12288, this, 2, &task, 1) != pdPASS)
            task = nullptr;
    }
    ~Worker() {
        if (task) {
            invoke = nullptr;
            xTaskNotifyGive(task);
            xSemaphoreTake(joined, portMAX_DELAY);
        }
        if (joined)
            vSemaphoreDelete(joined);
    }
    template <class F> void split(int n, F fn) {
        if (!task || n < 2) {
            fn(0, n);
            return;
        }
        int mid = n / 2;
        auto work = [&]() { fn(mid, n); };
        context = &work;
        invoke = [](void *p) { (*static_cast<decltype(work) *>(p))(); };
        xTaskNotifyGive(task);
        fn(0, mid);
        xSemaphoreTake(joined, portMAX_DELAY);
    }
};
static Worker *worker;
extern "C" void chibi_dot16_tile(const int16_t *, const int16_t *, int, int, int32_t *);
static float quantize(const float *a, int16_t *out, int width) {
    float peak = 1e-10f;
    for (int k = 0; k < width; k++)
        peak = max(peak, fabsf(a[k]));
    float factor = 16000.f / peak;
    for (int k = 0; k < width; k++) {
        int r;
        asm("round.s %0, %1, 0" : "=a"(r) : "f"(a[k] * factor));
        out[k] = int16_t(r);
    }
    return peak * (1.f / 16000.f);
}
#endif
static Vec linear(const Vec &x, const string &name) {

    bool proj = name.ends_with("in_proj");
    auto w = tensor(name + (proj ? "_weight" : ".weight"));
    int n = x.size() / w.width;
    Vec y(n * w.rows), bias(w.rows);
    if (name != "yembed.1")
        tensor(name + (proj ? "_bias" : ".bias")).row(0, bias.data());
#ifdef ESP_PLATFORM
    if (w.width % 32 == 0 && w.width <= 1024 && n > 0) {
        int capacity = int(arenaBytes / sizeof(int16_t));
        if (arena && n <= maxFrames) {
            alignas(16) float factors[maxFrames], scales[2][128];
            bool resident = (n + min(w.rows, 16)) * w.width <= capacity;
            const int available = (capacity - (resident ? n * w.width : 0)) / w.width;
            // Decode the next tile on CPU1 while CPU0 processes the current
            // tile. Both tasks join before the buffers swap roles.
            const bool overlap = resident && n >= 64 && available >= 32 && w.rows >= min(128, available);
            int banks = overlap ? 2 : 1;
            int cols = min(128, available / banks);
            vector<int16_t> ext(resident ? 0 : n * w.width);
            auto rows = static_cast<int16_t *>(arena);
            auto acts = resident ? rows + banks * cols * w.width : ext.data();
            worker->split(n, [&](int lo, int hi) {
                for (int j = lo; j < hi; ++j)
                    factors[j] = quantize(x.data() + j * w.width, acts + j * w.width, w.width);
            });
            auto decode = [&](int bank, int first, int lo, int hi) {
                alignas(16) float unpacked[1024];
                for (int i = lo; i < hi; i++) {
                    w.row(first + i, unpacked);
                    scales[bank][i] = quantize(unpacked, rows + (bank * cols + i) * w.width, w.width);
                }
            };
            auto product = [&](int bank, int first, int count) {
                alignas(16) int16_t local[1024];
                int32_t dots[128];
                auto weights = rows + bank * cols * w.width;
                for (int j = 0; j < n; ++j) {
                    auto a = acts + j * w.width;
                    if (!resident) {
                        memcpy(local, a, w.width * sizeof(int16_t));
                        a = local;
                    }
                    chibi_dot16_tile(a, weights, w.width, count, dots);
                    auto out = y.data() + j * w.rows + first;
                    auto b = bias.data() + first;
                    const float scale = factors[j];
                    for (int i = 0; i < count; ++i)
                        out[i] = b[i] + (128.f * float(dots[i])) * scales[bank][i] * scale;
                }
            };
            int bank = 0;
            for (int first = 0; first < w.rows; first += cols) {
                if (checkpoint())
                    return y;
                int count = min(cols, w.rows - first);
                if (!overlap || first == 0)
                    worker->split(count, [&](int lo, int hi) { decode(bank, first, lo, hi); });
                if (overlap && first + cols < w.rows) {
                    worker->split(2, [&](int lo, int hi) {
                        if (lo == 0)
                            product(bank, first, count);
                        if (hi == 2)
                            decode(bank ^ 1, first + cols, 0, min(cols, w.rows - first - cols));
                    });
                    bank ^= 1;
                } else
                    product(bank, first, count);
            }
            return y;
        }
    }
#endif
    // Expand a single output row, then reuse it across all input positions.
    alignas(16) float row[1024];
    for (int i = 0; i < w.rows; ++i) {
        if (!(i % 32) && checkpoint())
            break;
        w.row(i, row);
        for (int j = 0; j < n; ++j) {
            const float *a = x.data() + j * w.width;
            float s = bias[i], u = 0, v = 0, z = 0;
            int k = 0;
            for (; k + 3 < w.width; k += 4) {
                s += row[k] * a[k];
                u += row[k + 1] * a[k + 1];
                v += row[k + 2] * a[k + 2];
                z += row[k + 3] * a[k + 3];
            }
            for (; k < w.width; ++k)
                s += row[k] * a[k];
            y[j * w.rows + i] = (s + u) + (v + z);
        }
    }
    return y;
}
static void norm(Vec &x, const string &name) {
    auto scale = tensor(name + ".weight");
    int d = scale.width;
    Vec w(d), b(d);
    scale.row(0, w.data());
    tensor(name + ".bias").row(0, b.data());
    auto run = [&](int start, int end) {
        for (int i = start * d; i < end * d; i += d) {
            float mean = 0, var = 0;
            for (int k = 0; k < d; ++k)
                mean += x[i + k];
            mean /= d;
            for (int k = 0; k < d; ++k) {
                float v = x[i + k] - mean;
                var += v * v;
            }
            float inv = 1.f / sqrtf(var / d + 1e-5f);
            for (int k = 0; k < d; ++k)
                x[i + k] = (x[i + k] - mean) * inv * w[k] + b[k];
        }
    };
#ifdef ESP_PLATFORM
    worker->split(x.size() / d, run);
#else
    run(0, x.size() / d);
#endif
}
#ifdef ESP_PLATFORM
// Evaluate exp(x) for x <= 0 via 2^(-k) and a polynomial on [-ln2, 0].
static inline float softExp(float x) {
    if (x < -32.f)
        return 0.f;
    int k = int(-1.44269504f * x);
    float t = x + float(k) * .69314718f;
    uint32_t exponent = uint32_t(127 - k) << 23;
    float scale;
    memcpy(&scale, &exponent, 4);
    return scale *
           (1 + t * (1 + t * (.5f + t * (1.f / 6 + t * (1.f / 24 + t * (1.f / 120 +
                                                                        t * (1.f / 720 + t / 5040)))))));
}
#endif
static Vec attention(const Vec &x, const string &name, bool speech, const Vec *memory = nullptr) {
    int d = speech ? 192 : 256, h = d / 4, n = x.size() / d, m = memory ? memory->size() / d : n;
    string input = name + (speech ? ".qkv" : ".in_proj");
    Vec q = linear(x, input), cross;
    if (memory)
        cross = linear(*memory, input);
    Vec mixed(n * d), scores(m);
    {
        const Vec &kv = memory ? cross : q;
        if (speech) {
#ifdef ESP_PLATFORM

            if (phaseTable && n <= maxFrames && computed < n) {
                for (int k = 0; k < h; k += 2) {
                    float freq = powf(1e4f, -float(k) / h);
                    for (int i = computed; i < n; ++i) {
                        phaseTable[i * h + k] = cosf(i * freq);
                        phaseTable[i * h + k + 1] = sinf(i * freq);
                    }
                }
                computed = n;
            }
#endif
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < h; k += 2) {
                    float c, s;
#ifdef ESP_PLATFORM
                    if (phaseTable && n <= maxFrames) {
                        c = phaseTable[i * h + k];
                        s = phaseTable[i * h + k + 1];
                    } else
#endif
                    {
                        float angle = i * powf(1e4f, -float(k) / h);
                        c = cosf(angle);
                        s = sinf(angle);
                    }
                    for (int j = 0; j < 2 * d; j += h) {
                        float *p = q.data() + i * 3 * d + j + k;
                        float a = p[0], b = p[1];
                        p[0] = a * c - b * s;
                        p[1] = a * s + b * c;
                    }
                }
        }
#ifdef ESP_PLATFORM
        // Process one head at a time. Pack keys by token and values by channel
        // so both products can use aligned contiguous dot products in SRAM.
        int stride = (m + 3) & ~3;
        size_t bytes = 2 * stride * h * sizeof(float);
        if (arena && bytes / 2 <= arenaBytes && m <= maxFrames) {
            // For long utterances one matrix fits in SRAM. Store the attention
            // probabilities temporarily and reuse the key buffer for values.
            const bool separate = bytes > arenaBytes;
            Vec saved(separate ? n * stride : 0), inverse(separate ? n : 0);
            auto keys = static_cast<float *>(arena);
            auto values = separate ? keys : keys + stride * h;

            const float attScale = 1.f / sqrtf(float(h));
            for (int head = 0; head < d; head += h) {
                for (int j = 0; j < m; ++j) {
                    auto src = kv.data() + j * 3 * d + d + head;
                    memcpy(keys + j * h, src, h * sizeof(float));
                    if (!separate)
                        for (int k = 0; k < h; ++k)
                            values[k * stride + j] = src[d + k];
                }
                if (!separate)
                    for (int k = 0; k < h; ++k)
                        for (int j = m; j < stride; ++j)
                            values[k * stride + j] = 0;
                if (checkpoint())
                    return mixed;
                worker->split(n, [&](int lo, int hi) {
                    alignas(16) float weights[maxFrames + 4]{}, query[64];
                    for (int i = lo; i < hi; ++i) {
                        memcpy(query, q.data() + i * 3 * d + head, h * sizeof(float));
                        float peak = -1e30f;
                        for (int j = 0; j < m; ++j) {
                            float dot;
                            dsps_dotprod_f32_aes3(query, keys + j * h, &dot, h);
                            weights[j] = dot * attScale;
                            peak = max(peak, weights[j]);
                        }
                        float total = 0;
                        for (int j = 0; j < m; ++j) {
                            float v = softExp(weights[j] - peak);
                            weights[j] = v;
                            total += v;
                        }
                        float inv = 1.f / total;
                        if (separate) {
                            memcpy(saved.data() + i * stride, weights, stride * sizeof(float));
                            inverse[i] = inv;
                            continue;
                        }
                        auto dst = mixed.data() + i * d + head;
                        for (int k = 0; k < h; ++k) {
                            float dot;
                            dsps_dotprod_f32_aes3(weights, values + k * stride, &dot, stride);
                            dst[k] = dot * inv;
                        }
                    }
                });
                if (separate) {
                    if (checkpoint())
                        return mixed;
                    for (int j = 0; j < stride; ++j) {
                        for (int k = 0; k < h; ++k)
                            values[k * stride + j] = j < m ? kv[j * 3 * d + 2 * d + head + k] : 0.f;
                    }
                    worker->split(n, [&](int lo, int hi) {
                        alignas(16) float weights[maxFrames + 4];
                        for (int i = lo; i < hi; ++i) {
                            memcpy(weights, saved.data() + i * stride, stride * sizeof(float));
                            float inv = inverse[i];
                            auto dst = mixed.data() + i * d + head;
                            for (int k = 0; k < h; ++k) {
                                float dot;
                                dsps_dotprod_f32_aes3(weights, values + k * stride, &dot, stride);
                                dst[k] = dot * inv;
                            }
                        }
                    });
                }
            }
        } else
#endif
            for (int i = 0; i < n; ++i) {
                if (checkpoint())
                    break;
                for (int head = 0; head < d; head += h) {
                    auto query = q.data() + i * 3 * d + head;
                    float maxScore = -1e30f;
                    for (int j = 0; j < m; ++j) {
                        auto key = kv.data() + j * 3 * d + d + head;
                        float dot = 0;
                        for (int k = 0; k < h; ++k)
                            dot += query[k] * key[k];
                        scores[j] = dot / sqrtf(float(h));
                        maxScore = max(maxScore, scores[j]);
                    }
                    float sum = 0;
                    for (float &v : scores) {
                        v = expf(v - maxScore);
                        sum += v;
                    }
                    auto out = mixed.data() + i * d + head;
                    for (int j = 0; j < m; ++j) {
                        auto val = kv.data() + j * 3 * d + 2 * d + head;
                        float factor = scores[j] / sum;
                        for (int k = 0; k < h; ++k)
                            out[k] += val[k] * factor;
                    }
                }
            }
    }
    return linear(mixed, name + (speech ? ".out" : ".out_proj"));
}

static void activate(Vec &x, bool speech) {

#ifdef ESP_PLATFORM
    if (speech) {
        static float lut[1281];
        if (!lut[1280]) {
            for (int i = 0; i <= 1280; ++i) {
                float a = i / 256.f;
                lut[i] = .5f * a * (1.f + erff(a * .70710678f));
            }
        }
        worker->split(x.size(), [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j) {
                float &v = x[j];
                float t = fabsf(v) * 256.f;
                if (t >= 1280)
                    v = max(v, 0.f);
                else {
                    int i = int(t);
                    float a = lut[i] + (t - i) * (lut[i + 1] - lut[i]);
                    v = v < 0 ? a + v : a;
                }
            }
        });
        return;
    }
#endif
    for (float &v : x)
        v = speech ? 0.5f * v * (1.f + erff(v * 0.70710678f)) : max(0.f, v);
}
static Vec depthwise(const Vec &x, const string &name) {

    Vec y(x.size()), b(192);
    tensor(name + ".bias").row(0, b.data());
    auto w = tensor(name + ".weight");
    float taps[192][7];
    for (int i = 0; i < 192; ++i)
        w.row(i, taps[i]);
    auto channels = [&](int start, int end) {
        for (int j = start * 192; j < end * 192; j += 192) {
            int lo = max(-3, -j / 192), hi = min(3, (int(x.size()) - j) / 192 - 1);
            for (int i = 0; i < 192; ++i) {
                float v = b[i];
                for (int k = lo; k <= hi; ++k)
                    v += x[j + i + k * 192] * taps[i][k + 3];
                y[j + i] = v;
            }
        }
    };
#ifdef ESP_PLATFORM
    worker->split(x.size() / 192, channels);
#else
    channels(0, x.size() / 192);
#endif
    return y;
}
static void stack(Vec &x, const string &name, int layers, const Vec *memory = nullptr) {
    bool speech = name[0] == 't';
    for (int i = 0; i < layers; ++i) {
        if (checkpoint())
            return;
        string at = name + (speech ? ".blocks." : ".layers.") + to_string(i);
        Vec y = x;
        norm(y, at + ".norm1");
        add(x, attention(y, at + (speech ? ".attention" : ".self_attn"), speech));
        if (memory) {
            y = x;
            norm(y, at + ".norm2");
            add(x, attention(y, at + ".multihead_attn", false, memory));
        }
        y = x;
        norm(y, at + (memory ? ".norm3" : ".norm2"));
        if (speech)
            y = depthwise(y, at + ".depthwise");
        y = linear(y, at + (speech ? ".expand" : ".linear1"));
        activate(y, speech);
        add(x, linear(y, at + (speech ? ".project" : ".linear2")));
    }
    if (speech)
        norm(x, name + ".norm");
}

template <size_t N> int findId(const char *const (&names)[N], const string &value) {
    for (size_t i = 0; i < N; ++i)
        if (value == names[i])
            return i;
    return -1;
}
static int best(const Vec &values, int row, int width) {
    auto start = values.begin() + row * width;
    return int(max_element(start, start + width) - start);
}
struct Input {
    vector<int> ids, pitch;
    void push(int id, int level = 0) {
        ids.push_back(id);
        pitch.push_back(level);
    }
};

// The conversation engine supplies phonetic kana separately from the LCD
// caption. Keep the contextual encoder and the accent/pitch heads.
static bool readText(const string &text, Input &out, const char *caption) {
    vector<int> chars;
    vector<string> reading;
    auto collect = [&](const string &src, bool phonetic) {
        for (size_t i = 0; i < src.size();) {
            size_t start = i++;
            while (i < src.size() && (src[i] & 0xc0) == 0x80)
                ++i;
            auto c = src.substr(start, i - start);
            if (c == "？")
                c = "?";
            if (c == "！")
                c = "!";
            if (c == "、")
                c = "。";
            int id = findId(alphabet, c);
            if (id < 0 || chars.size() >= 32)
                return false;
            chars.push_back(id);
            if (!phonetic || c == "。" || c == "?" || c == "!" || c == " " || c == "." || c == ",")
                continue;
            if (c >= "ぁ" && c <= "ゖ" && c.size() == 3) {
                unsigned cp = ((c[1] & 63) << 6) | (c[2] & 63);
                cp += 0x60;
                c[1] = char(0x80 | (cp >> 6));
                c[2] = char(0x80 | (cp & 63));
            }
            reading.push_back(c);
        }
        return !chars.empty();
    };
    if (!collect(text, true) || reading.empty())
        return false;
    if (caption && *caption) {
        auto saved = chars;
        chars.clear();
        if (!collect(caption, false))
            chars = std::move(saved);
    }
    auto x = linear(embeddings("yembed.0", chars), "yembed.1");
    position(x, "ypos", 256, 32);
    stack(x, "yencoder", 6);
    if (cancelled)
        return false;
    vector<int> ids;
    for (size_t i = 0; i < reading.size(); ++i) {
        int pair = i + 1 < reading.size() ? findId(moras, reading[i] + reading[i + 1]) : -1;
        int id = pair >= 0 ? pair : findId(moras, reading[i]);
        if (id < 0 || ids.size() >= 96)
            return false;
        ids.push_back(id);
        if (pair >= 0)
            ++i;
    }
    if (ids.empty() || cancelled)
        return false;
    auto accent = embeddings("yaccent.embed", ids);
    position(accent, "yaccent.pos", 256, 96);
    stack(accent, "yaccent.decoder", 2, &x);
    norm(accent, "yaccent.norm");
    auto fall = linear(accent, "yaccent.fall");
    auto boundary = linear(accent, "yaccent.boundary");
    auto stretch = linear(accent, "yaccent.long");
    string label = "YOMI:";
    out.push(1);
    int vowel = 0, last = 0;
    for (int i = 0; i < int(ids.size());) {
        int end = i, nucleus = -1;
        while (end < int(ids.size())) {
            if (nucleus < 0 && best(fall, end, 2))
                nucleus = end;
            if (best(boundary, end++, 3))
                break;
        }
        for (int j = i; j < end; ++j) {
            int id = ids[j], onset = moraPhones[id][0], v = moraPhones[id][1];
            label += moras[id];
            if (best(fall, j, 2))
                label += "'";
            if (!strcmp(moras[id], "ー"))
                v = last == 35 ? 35 : vowel;
            if (!v)
                return false;
            if (!onset && best(stretch, j, 2) && ((last == 12 && v == 10) || (last == 11 && v == 9)))
                v = last;
            int level = (j == i || (nucleus >= 0 && j > nucleus)) ? 1 : 2;
            if (j == nucleus)
                level = 3;
            if (onset)
                out.push(onset, level);
            out.push(v, level);
            if (v >= 8 && v <= 12)
                vowel = v;
            last = v;
        }
        if (end < int(ids.size())) {
            bool pause = best(boundary, end - 1, 3) == 2;
            out.push(pause ? 5 : 3);
            label += pause ? "_" : "/";
        }
        i = end;
    }
    string endMark = caption && *caption ? caption : text;
    if (endMark.ends_with("？") || endMark.ends_with("?"))
        out.push(6);
    else if (endMark.ends_with("！") || endMark.ends_with("!"))
        out.push(7);
    else if (endMark.ends_with("。") || endMark.ends_with("."))
        out.push(5);
    out.push(2);
    auto voiceless = [](int id) {
        switch (id) {
        case 18:
        case 20:
        case 22:
        case 25:
        case 27:
        case 32:
        case 37:
        case 38:
        case 39:
        case 40:
        case 42:
        case 44:
        case 48:
        case 49:
        case 51:
            return true;
        default:
            return false;
        }
    };
    for (size_t i = 1; i + 1 < out.ids.size(); ++i) {
        int &v = out.ids[i];
        if ((v != 9 && v != 10) || !voiceless(out.ids[i - 1]))
            continue;
        size_t k = i + 1;
        if (out.ids[k] == 3)
            ++k;
        bool final = out.ids[k] < 8;
        if (final ? (out.ids[i - 1] == 20 && v == 10) : (out.pitch[i] != 3 && voiceless(out.ids[k]))) {
            v += 5;
            i = k;
        }
    }
    return !checkpoint(label.c_str());
}

static Vec durationLayer(const Vec &x, int d, int which) {
    string suffix = to_string(which);
    Vec padded(x.size() + 2 * d);
    copy(x.begin(), x.end(), padded.begin() + d);
    Vec patches(3 * x.size());
    for (size_t i = 0; i < x.size(); i += d)
        copy_n(padded.data() + i, 3 * d, patches.data() + 3 * i);
    auto y = linear(patches, "tduration.conv" + suffix);
    activate(y, true);
    norm(y, "tduration.norm" + suffix);
    return y;
}

struct Spectrum {
    Vec f0, harmonic, noise;
    int lead, trail;
};
static bool predict(const Input &in, Spectrum &spec, float speed) {
    const int voice = kohakuVoice;
    auto hidden = embeddings("ttokens", in.ids);
    add(hidden, embeddings("tstress", in.pitch));
    auto speaker = embeddings("tvoices", {voice});
    for (size_t i = 0; i < hidden.size(); ++i)
        hidden[i] += speaker[i % 192];
    stack(hidden, "tencoder", 4);
    if (cancelled)
        return false;
    auto d = durationLayer(hidden, 192, 1);
    d = durationLayer(d, 128, 2);
    d = linear(d, "tduration.out");
    vector<int> owner;
    Vec pos;
    for (size_t i = 0; i < in.ids.size(); ++i) {
        int token = in.ids[i];
        int n = max(1, int(nearbyintf(expm1f(clamp(d[2 * i], 0.f, 5.9939614f)) / speed)));
        if (token < 8 && token != 1 && token != 2 && d[2 * i + 1] <= 0)
            n = 0;
        if (owner.size() + n > maxFrames)
            return false;
        if (!i)
            spec.lead = n;
        if (i + 1 == in.ids.size())
            spec.trail = n;
        for (int j = 0; j < n; ++j) {
            owner.push_back(i);
            float t = (j + .5f) / n;
            pos.insert(pos.end(), {t, 1 - t, log1pf(float(n)) * .25f});
        }
    }
    string info = "CHIBI_FRAMES:" + to_string(owner.size());
    if (checkpoint(info.c_str()))
        return false;
    auto x = linear(pos, "tframe_position");
    speaker = embeddings("tframe_voices", {voice});
    for (size_t i = 0; i < x.size(); ++i)
        x[i] += hidden[owner[i / 192] * 192 + i % 192] + speaker[i % 192];
    stack(x, "tprosody_stack", 2);
    if (checkpoint("CHIBI:prosody"))
        return false;
    auto melody = linear(x, "tprosody_head");
    for (size_t i = 0; i < owner.size(); ++i) {
        int id = in.ids[owner[i]];
        spec.f0.push_back(clamp(200.f * expf(melody[3 * i]), 50.f, 1100.f));
        melody[3 * i] = clamp(melody[3 * i], -2.f, 1.8f);
        melody[3 * i + 1] = (id >= 8 && id <= 12) || melody[3 * i + 1] > 0 ? 1.f : 0.f;
        melody[3 * i + 2] = clamp(melody[3 * i + 2], -4.5f, 3.f);
    }
    add(x, linear(melody, "tprosody_projection"));
    stack(x, "tacoustic_stack", 5);
    if (checkpoint("CHIBI:acoustic"))
        return false;
    spec.harmonic = linear(x, "tvocoder.harmonic");
    spec.noise = linear(x, "tvocoder.noise");
    return !cancelled;
}

constexpr float pi = 3.14159265358979323846f;
struct Complex {
    float re = 0, im = 0;
    Complex operator*(Complex b) const { return {re * b.re - im * b.im, re * b.im + im * b.re}; }
};
static void fft(Complex *x, Complex *roots, int n, bool fast, bool inverse = false) {
#ifdef ESP_PLATFORM
    if (fast) {
        // Private twiddles avoid modifying the FFT tables used by ASR.
        static_assert(sizeof(Complex) == 2 * sizeof(float));
        auto ptr = reinterpret_cast<float *>(x);
        if (inverse)
            for (int k = 0; k < n; ++k)
                x[k].im = -x[k].im;
        dsps_fft2r_fc32_aes3_(ptr, n, reinterpret_cast<float *>(roots));
        dsps_bit_rev_fc32_ansi(ptr, n);
        if (inverse)
            for (int k = 0; k < n; ++k)
                x[k].im = -x[k].im;
        return;
    }
#endif
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n / 2;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            swap(x[i], x[j]);
    }
    for (int w = 2; w <= n; w *= 2)
        for (int i = 0; i < n; i += w) {
            for (int j = 0; j < w / 2; ++j) {
                Complex factor = roots[j * (n / w)];
                if (inverse)
                    factor.im = -factor.im;
                auto a = x[i + j], b = x[i + j + w / 2] * factor;
                x[i + j] = {a.re + b.re, a.im + b.im};
                x[i + j + w / 2] = {a.re - b.re, a.im - b.im};
            }
        }
}
static float uniform(uint32_t i) {
    uint32_t state = 0x9e3779b9u + 0x6d2b79f5u * (i + 1);
    uint32_t z = (state ^ (state >> 15)) * (state | 1);
    z ^= z + ((z ^ (z >> 7)) * (z | 61));
    return ((z ^ (z >> 14)) >> 8) * 0x1p-24f;
}
static Vec source(const Vec &f0, bool voiced) {
    Vec src(f0.size() * 256);
    if (!voiced) {
        for (size_t i = 0; i < src.size(); i += 2) {
            float radius = sqrtf(-2.f * logf(1.f - uniform(i)));
            float angle = 2 * pi * uniform(i + 1);
            src[i] = radius * cosf(angle);
            src[i + 1] = radius * sinf(angle);
        }
        return src;
    }
    float phase = 0;
    for (size_t i = 0; i < f0.size(); ++i) {
        float a = logf(f0[i]), b = logf(f0[min(i + 1, f0.size() - 1)]);
        for (int j = 0; j < 256; ++j) {
            float f = expf(a + (b - a) * (j / 256.f));
            phase += f / sampleRate;
            phase -= floorf(phase);
            float angle = 2 * pi * phase;
            float count = .47f * sampleRate / f, whole = floorf(count);
            float divisor = 2 * sinf(angle * .5f);
            float core = fabsf(divisor) < 1e-6f ? whole : sinf((whole + .5f) * angle) / divisor - .5f;
            src[i * 256 + j] = (core + (count - whole) * cosf((whole + 1) * angle)) * sqrtf(2.f / count);
        }
    }
    return src;
}

// Overlap-add harmonic and noise sources with the neural cepstral envelopes.
static void filter(const Spectrum &s, Vec &audio, bool voiced) {
    const int n = voiced ? 512 : 256, hop = n / 4, steps = 256 / hop, frames = s.f0.size();
    const auto &coeff = voiced ? s.harmonic : s.noise;
    const int width = voiced ? 98 : 36;
    Vec src = source(s.f0, voiced), window(n);
    bool fast = false;
    Complex *roots = nullptr;
    vector<Complex> fallback;
#ifdef ESP_PLATFORM
    if (arena && arenaBytes >= 3 * 768 * sizeof(Complex)) {
        roots = static_cast<Complex *>(arena) + (voiced ? 0 : 3 * 512);
        fast = true;
    }
#endif
    if (!fast) {
        fallback.resize(3 * n);
        roots = fallback.data();
    }
    auto frame = roots + n, cep = frame + n;
    for (int i = 0; i < n; ++i) {
        float a = 2 * pi * i / n;
        roots[i] = {cosf(a), -sinf(a)};
        window[i] = (1 - roots[i].re) * .5f;
    }
#ifdef ESP_PLATFORM
    if (fast) {
        auto tw = reinterpret_cast<float *>(roots);
        dsps_gen_w_r2_fc32(tw, n);
        dsps_bit_rev_fc32_ansi(tw, n / 2);
    }
#endif
    for (int f = 0; f < frames * steps + 3; ++f) {
        if (voiced && checkpoint())
            return;
        int offset = f * hop - n / 2;
        for (int j = 0; j < n; ++j) {
            int k = offset + j;
            frame[j] = {k >= 0 && k < int(src.size()) ? src[k] * window[j] : 0.f, 0};
        }
        int sub = min(f, frames * steps - 1);
        auto row = coeff.data() + sub / steps * width;
        auto next = coeff.data() + min((sub + 1) / steps, frames - 1) * width;
        fill(cep, cep + n, Complex{});
        for (int j = 0; j < width - steps; ++j) {
            int k = j < 80 ? j : n - 1 - (j - 80);
            float lifter = !j ? 2.f : 4.f / (4 + min(k, n - k));
            cep[k].re = lifter * (voiced ? .5f * (row[j] + next[j]) : row[j]);
        }
        cep[0].re += row[width - steps + sub % steps];
        fft(frame, roots, n, fast);
        fft(cep, roots, n, fast);
        for (int j = 0; j <= n / 2; ++j) {
            float mag = expf(clamp(cep[j].re, -14.f, 6.f)), angle = cep[j].im;
            auto z = frame[j] * Complex{mag * cosf(angle), mag * sinf(angle)};
            frame[j] = z;
            if (j && j < n / 2)
                frame[n - j] = {z.re, -z.im};
        }
        fft(frame, roots, n, fast, true);
        for (int j = 0; j < n; ++j) {
            int k = offset + j;
            if (k < 0 || k >= int(audio.size()))
                continue;
            float weight = 1.5f;
            if (k < hop)
                weight -= window[k + 3 * hop] * window[k + 3 * hop];
            audio[k] += frame[j].re * window[j] / (n * weight);
        }
    }
}
bool synthesize(const char *text, int16_t *pcm, size_t &samples, Progress progress, const char *caption,
                float speed) {
    notify = progress;

    cancelled = false;
    samples = 0;
#ifdef ESP_PLATFORM
    Scratch scratch;
    unique_ptr<float, decltype(&free)> phases(
        static_cast<float *>(
            heap_caps_malloc(maxFrames * 48 * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)),
        &free);
    phaseTable = phases.get();
    computed = 0;
    struct ResetTable {
        ~ResetTable() { phaseTable = nullptr; }
    } reset;
    Worker aux;
    worker = &aux;
    struct ResetWorker {
        ~ResetWorker() { worker = nullptr; }
    } resetWorker;
#endif
    Mapping map;
    if (!map.open()) {
        checkpoint("CHIBI:bad_weights");
        return false;
    }
    Input input;
    if (!readText(text, input, caption))
        return false;
    Spectrum spec;
    if (!predict(input, spec, speed))
        return false;
    Vec audio(spec.f0.size() * 256);
#ifdef ESP_PLATFORM
    Vec noise(audio.size());
    worker->split(2, [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i)
            filter(spec, i ? noise : audio, i == 0);
    });
    add(audio, noise);
#else
    filter(spec, audio, true);
    if (cancelled)
        return false;
    filter(spec, audio, false);
#endif
    if (cancelled)
        return false;
    float peak = 0;
    auto rise = [](float t) { return .5f - .5f * cosf(pi * clamp(t - 1, 0.f, 1.f)); };
    for (size_t i = 0; i < audio.size(); ++i) {
        float &v = audio[i];
        if (!isfinite(v))
            return false;
        if (i < 128u * spec.lead || audio.size() - i < 128u * spec.trail)
            v *= rise(i / (64.f * spec.lead)) * rise((audio.size() - i) / (64.f * spec.trail));
        peak = max(peak, fabsf(v));
    }
    if (peak < .001f)
        return false;
    for (size_t i = 0; i < audio.size(); ++i)
        pcm[i] = lrintf(audio[i] * (30000.f / max(1.f, peak)));
    samples = audio.size();
    return true;
}
} // namespace chibi
