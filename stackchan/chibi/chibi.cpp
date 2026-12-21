// K151 short-utterance port of Simulacra chibi-runtime (Apache-2.0).
// Q3 block reader, bounded buffers and native ESP32-S3 inference.
#include "chibi.hpp"
#include "acoustic_plan.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <bit>
#include <utility>
#include <vector>
#ifdef ESP_PLATFORM
#include "esp_attr.h"
extern "C" uint32_t chibi_abs_peak(const float *, int, uint32_t);
extern "C" uint32_t chibi_peak(const float *, int);
extern "C" void chibi_rotate48(float *, const float *, const float *);
extern "C" void chibi_softmax(float *, int, float *, const float *);
extern "C" void chibi_attention_tile(const float *, const float *, int, int, float *, const float *);
extern "C" void chibi_zip(float *, const float *, const float *, int);
extern "C" void chibi_dot2x2(const float *, const float *, int, int, float *const *, const float *);
extern "C" void chibi_zip_values48(float *, const float *, const float *, int);
extern "C" void chibi_rotate_pair48(float *, const float *, const float *, const float *, const float *);
#include "dsps_fft2r.h"
#include "row_transfer.hpp"
#include "tile_layout.hpp"
#include "attention_layout.hpp"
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
// Large tensors live in PSRAM. Avoid a separate zero-fill pass only
// when the producer overwrites every element, including padding.
template <typename T> struct TensorAllocator : allocator<T> {
    using allocator<T>::allocator;
#ifdef ESP_PLATFORM
    // Align large tensors to the S3 cache line. Full 192- and 640-channel
    // speech rows then start on a line boundary, even in PSRAM.
    static constexpr size_t externalThreshold = 16384 / sizeof(T);
    T *allocate(size_t n) {
        if (n < externalThreshold)
            return allocator<T>::allocate(n);
        if (n <= SIZE_MAX / sizeof(T)) {
            const size_t bytes = n * sizeof(T);
            auto p = heap_caps_aligned_alloc(64, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            if (!p)
                p = heap_caps_malloc(bytes, MALLOC_CAP_8BIT);
            if (p)
                return static_cast<T *>(p);
        }
        std::__throw_bad_alloc();
    }
    void deallocate(T *p, size_t n) {
        if (n < externalThreshold)
            allocator<T>::deallocate(p, n);
        else
            heap_caps_free(p);
    }
#endif
    template <class U> struct rebind { using other = TensorAllocator<U>; };
    template <class U> void construct(U *p) { ::new (p) U; }
    template <class U, class... A> void construct(U *p, A&&... args) {
        ::new (p) U(std::forward<A>(args)...);
    }
};
using Vec = vector<float, TensorAllocator<float>>;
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
static void preparePhases() {
    if (phaseTable)
        return;
    constexpr int h = 48;
    phaseTable = static_cast<float *>(heap_caps_aligned_alloc(
        64, maxFrames * h * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!phaseTable)
        return;
    for (int k = 0; k < h; k += 2) {
        const float freq = powf(1e4f, -float(k) / h);
        for (int i = 0; i < maxFrames; ++i) {
            phaseTable[i * h + k] = cosf(i * freq);
            phaseTable[i * h + k + 1] = sinf(i * freq);
        }
    }
}
#endif
static const uint8_t *data[std::size(regions)];
static Progress notify;
static bool cancelled;
#ifdef ESP_PLATFORM
static int64_t notifyAt;
void requestProgressAt(int64_t us) { notifyAt = us; }
#endif
static bool checkpoint(const char *stage = nullptr) {
#ifdef ESP_PLATFORM
    static int64_t next;
    auto now = esp_timer_get_time();
    if (notifyAt && now >= notifyAt)
        notifyAt = 0;
    else if (!stage && now < next)
        return cancelled;
    next = now + 80000;

    // Poll head and power as often as before. Give the idle task a
    // chance to run periodically, separate from the UI update rate.
    static int64_t nextYield;
    if (now >= nextYield) {
        nextYield = now + 240000;
        vTaskDelay(1);
    }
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

#ifdef K151_DISTILLED
extern "C" void student_prepare();
extern "C" int student_render(const int8_t *, const int8_t *, const char *, float, int16_t *, int);
#endif
bool verifyWeights() {
    Mapping map;
    if (!map.open())
        return false;
#ifdef ESP_PLATFORM
    preparePhases();
#ifdef K151_DISTILLED
    student_prepare();
#endif
#endif
    return true;
}

#ifdef ESP_PLATFORM
// The IDF build emits an out-of-line memcpy for a four-byte float.
static inline float fromBits(uint32_t v) {
    float x;
    asm("wfr %0, %1" : "=f"(x) : "a"(v));
    return x;
}
#else
static float fromBits(uint32_t v) { return bit_cast<float>(v); }
#endif

static inline __attribute__((always_inline)) float half(const uint8_t *p) {
    unsigned bits = p[0] | (unsigned(p[1]) << 8);
    int exp = (bits >> 10) & 31;
    unsigned magnitude = bits & 1023;
    float f;
    if (exp) {
        unsigned word = ((exp + 112u) << 23) | (magnitude << 13);
        f = fromBits(word);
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
static const Tensor &tensor(const string &name) {
    // prepare.py emits the layout in ascending tensor-name order.
    auto it = lower_bound(begin(tensors), end(tensors), name,
                          [](const Tensor &t, const string &key) { return key.compare(t.name) > 0; });
    if (it != end(tensors) && name == it->name)
        return *it;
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
        // 104 KiB fits both 48-wide FP32 matrices for up to 276 frames.
        for (size_t bytes : {144u * 1024, 128u * 1024, 112u * 1024, 104u * 1024, 96u * 1024, 80u * 1024, 72u * 1024, 64u * 1024,
                             56u * 1024, 48u * 1024, 32u * 1024, 24u * 1024}) {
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
    // Run consecutive stages on the two pinned cores with just one
    // FreeRTOS dispatch. At each bank swap publish completed writes and
    // wait for the other core to stop reading that bank.
    template <class F> void stages(int count, F fn) {
        if (!task || count < 2 || xPortGetCoreID() != 0 || xTaskGetCoreID(nullptr) != 0) {
            for (int step = 0; step < count; ++step)
                fn(step, 0, 2);
            return;
        }
        unsigned done[2] = {};
        split(2, [&](int lo, int hi) {
            for (unsigned step = 0; step < unsigned(count); ++step) {
                fn(step, lo, hi);
                if (step + 1 == unsigned(count))
                    break;
                __atomic_store_n(&done[lo], step + 1, __ATOMIC_RELEASE);
                while (__atomic_load_n(&done[lo ^ 1], __ATOMIC_ACQUIRE) <= step) {}
            }
        });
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
extern "C" void chibi_project3(float *, const float *, const float *);
extern "C" void chibi_store4(const int32_t *, const float *, const float *, const float *, int, float *);
extern "C" void chibi_accumulate4(const int32_t *, const float *, const float *, const float *, int, float *);
static bool beforePlayback;
// The current utterance owns this handoff only while the acoustic stack
// is running. Its pitch trajectory is complete by then.
struct SourceJob {
    const Vec *pitch = nullptr;
    Vec samples;
    int count = 0;
    float a = 0, b = 0, phase = 0, completePhase = 0;

    void advance(int budget);
};
static SourceJob *sourceJob;
extern "C" void chibi_dot16_tile(const int16_t *, const int16_t *, int, int, int32_t *);
static Kernel kernel = Kernel::Mixed;
const char *kernelName() {
    if (kernel == Kernel::Block) return "block";
    if (kernel == Kernel::Full) return "full";
    return "mixed";
}
void setKernel(Kernel value) { kernel = value; }
template <class T> constexpr float limitFor = sizeof(T) == 1 ? 127.f : 16000.f;
extern "C" void chibi_pack8(const float *, int8_t *, int, const float *);
extern "C" void chibi_pack16(const float *, int16_t *, int, const float *);
template <class T> static float quantize(const float *a, T *out, int width, uint32_t largest = 0) {
    // Tile widths are multiples of 32. Keep a scalar tail for other callers.
    if (!largest) {
        largest = chibi_abs_peak(a, width / 8, bit_cast<uint32_t>(1e-10f));
        for (int k = width & ~7; k < width; ++k)
            largest = max(largest, bit_cast<uint32_t>(a[k]) & 0x7fffffffu);
    }
    const float peak = fromBits(largest);
    float factor = limitFor<T> / peak;
    if (!(uintptr_t(a) & 15) && !(width & 3)) {
        if constexpr (sizeof(T) == 1)
            chibi_pack8(a, out, width / 4, &factor);
        else
            chibi_pack16(a, out, width / 4, &factor);
        return peak * (1.f / limitFor<T>);
    }
#pragma GCC unroll 4
    for (int k = 0; k < width; k++) {
        int r;
        asm("round.s %0, %1, 0" : "=a"(r) : "f"(a[k] * factor));
        out[k] = T(r);
    }
    return peak * (1.f / limitFor<T>);
}
static inline int16_t rounded(float a) {
    int r;
    asm("round.s %0, %1, 0" : "=a"(r) : "f"(a));
    return int16_t(r);
}

struct Codebook {
    float scales[256], biases[256];
    void build(const uint8_t *base) {
        const float a = half(base), b = half(base + 2);
        const float da = (half(base + 4) - a) / 255.f, db = (half(base + 6) - b) / 255.f;
        for (int i = 0; i < 256; ++i) {
            scales[i] = a + da * i;
            biases[i] = b + db * i;
        }
    }
};
// Only the synthesis task builds this table, before dispatching either
// worker. Keep it off both task stacks. Workers only read until joined.
static Codebook q3Codes;
static_assert(offsetof(Codebook, biases) == 1024);
extern "C" void chibi_q3_row(const uint8_t *, int16_t *, int, const float *, const Codebook *, const float *);
alignas(16) static DRAM_ATTR const float q3Levels[8] = {0, 1, 2, 3, 4, 5, 6, 7};
extern "C" void chibi_unpack4_i8(const uint8_t *, int8_t *, int, const float *, const float *);
extern "C" void chibi_unpack4_i16(const uint8_t *, int16_t *, int, const float *, const float *);
alignas(16) static DRAM_ATTR const float q4Levels[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
template <class T> static void unpackWeights(const Tensor &w, int index, float peak, T *dst,
                                              const Codebook &codes) {
    auto base = data[w.region] + w.offset;
    const float factor = limitFor<T> / peak;
    if (sizeof(T) == 1 || w.type == 4) {
        auto p = base + index * (w.width / 32) * 20;
        if constexpr (sizeof(T) == 1)
            chibi_unpack4_i8(p, dst, w.width / 32, &factor, q4Levels);
        else
            chibi_unpack4_i16(p, dst, w.width / 32, &factor, q4Levels);
        return;
    }
    // Only Q4 acoustic matrices run with signed 8-bit products.
    if constexpr (sizeof(T) == 2) {
        auto p = base + 8 + index * (w.width / 32) * 14;
        chibi_q3_row(p, dst, w.width / 32, &factor, &codes, q3Levels);
    }
}

// Mirrors chibi-runtime crates/core/src/integer.rs. Store activation and
// weight blocks in the same padded layout to keep each SIMD load aligned.
struct alignas(16) Block8 {
    int8_t q[32];
    float scale, offset;
};
static_assert(sizeof(Block8) == 48);
extern "C" void chibi_block8_tile(const Block8 *, const Block8 *, int, int, float *, const float *);
extern "C" void chibi_dot8_tile(const int8_t *, const int8_t *, int, int, int32_t *);

static void block8(const Vec &x, const Tensor &w, const Vec &bias, Vec &y, int n) {
    int blocks = w.width / 32;
    int rowBytes = blocks * sizeof(Block8);
    int capacity = int(arenaBytes / rowBytes);
    bool resident = n + 12 <= capacity;
    int cols = min(128, capacity - (resident ? n : 0));
    auto rows = static_cast<Block8 *>(arena);
    vector<Block8> other(resident ? 0 : n * blocks);
    auto acts = resident ? rows + cols * blocks : other.data();
    worker->split(n * blocks, [&](int lo, int hi) {
        for (int i = lo; i < hi; i++) {
            const auto a = x.data() + i * 32;
            auto &r = acts[i];
            float peak = 0, sum[4] = {};
            for (int j = 0; j < 32; j++) {
                peak = max(peak, fabsf(a[j]));
                sum[j % 4] += a[j];
            }
            float factor = peak > 0 ? 127.f / peak : 0;
            for (int j = 0; j < 32; j++)
                r.q[j] = rounded(a[j] * factor);
            r.offset = (sum[0] + sum[1]) + (sum[2] + sum[3]);
            r.scale = peak / 127.f;
        }
    });
    for (int first = 0; first < w.rows; first += cols) {
        if (checkpoint())
            return;
        int count = min(cols, w.rows - first);
        worker->split(count * blocks, [&](int lo, int hi) {
            auto p = data[w.region] + w.offset + (first * blocks + lo) * 20;
            for (int i = lo; i < hi; i++, p += 20) {
                auto &r = rows[i];
                r.scale = half(p);
                r.offset = half(p + 2);
                for (int j = 0; j < 16; j++) {
                    unsigned v = p[4 + j];
                    r.q[j] = v & 15;
                    r.q[j + 16] = v >> 4;
                }
            }
        });
        Block8 local[32];
        for (int j = 0; j < n; j++) {
            auto a = acts + j * blocks;
            if (!resident) {
                memcpy(local, a, rowBytes);
                a = local;
            }
            chibi_block8_tile(a, rows, blocks, count, y.data() + j * w.rows + first, bias.data() + first);
        }
    }
}

struct alignas(8) GeluSegment { float value, slope; };
static GeluSegment lut[1281];
extern "C" uint32_t chibi_gelu_pairs(const float *, float *, int, const GeluSegment *, uint32_t);

static void initActivation() {
    if (lut[1280].value)
        return;
    for (int i = 0; i <= 1280; ++i) {
        float a = i / 256.f;
        lut[i].value = .5f * a * (1.f + erff(a * .70710678f));
        // Move the exact power-of-two multiplier from the distance
        // to the slope, keeping the same single FMA rounding.
        if (i)
            lut[i - 1].slope = (lut[i].value - lut[i - 1].value) * 256.f;
    }
}
static uint32_t gelu(const float *src, float *dst, int count) {
    uint32_t peak = bit_cast<uint32_t>(1e-10f);
    if (!((uintptr_t(src) | uintptr_t(dst)) & 7) && !(count & 1))
        return chibi_gelu_pairs(src, dst, count / 2, lut, peak);
    for (int j = 0; j < count; ++j) {
        float v = src[j], t = fabsf(v);
        if (t >= 5.f)
            v = max(v, 0.f);
        else {
            int i = int(t * 256.f);
            float a = lut[i].value + (t - i / 256.f) * lut[i].slope;
            v = v < 0 ? a + v : a;
        }
        dst[j] = v;
        peak = max(peak, bit_cast<uint32_t>(v) & 0x7fffffff);
    }
    return peak;
}

// While one bank is being quantized, drain the previous quantized
// rows and fetch the next activations into the other bank.
template<class T>
static bool streamGelu(const Vec &x, T *acts, float *factors, int n) {
    constexpr int width = 640;
    const int batch = activationRows<T>(arenaBytes);
    if (batch < 4 || ((uintptr_t(x.data()) | uintptr_t(acts)) & 63) ||
        !esp_ptr_external_ram(x.data()) || !esp_ptr_external_ram(acts) || !esp_ptr_dma_capable(arena))
        return false;
    auto &dma = transfers;
    if (!dma.open() ||
        esp_cache_msync(const_cast<float *>(x.data()), x.size() * 4, ESP_CACHE_MSYNC_FLAG_DIR_C2M) != ESP_OK ||
        esp_cache_msync(acts, n * width * sizeof(T), ESP_CACHE_MSYNC_FLAG_DIR_C2M |
                         ESP_CACHE_MSYNC_FLAG_INVALIDATE) != ESP_OK)
        return false;
    auto in = static_cast<float *>(arena);
    auto out = reinterpret_cast<T *>(in + 2 * batch * width);
    auto exchange = [&](int buf, int first) {
        for (int r = 0; r < batch; ++r) {
            int slot = (buf * batch + r) * width;
            int old = first + r - 2 * batch;
            if (old >= 0 && old < n)
                dma.add(out + slot, acts + old * width, width * sizeof(T));
            if (first + r < n)
                dma.add(x.data() + (first + r) * width, in + slot, width * sizeof(float));
        }
        dma.start();
    };
    exchange(0, 0);
    for (int j = 0, buf = 0; j < n + batch; j += batch, buf ^= 1) {
        dma.wait();
        if (!dma.ok())
            return false;
        exchange(buf ^ 1, j + batch);
        if (j < n)
            worker->split(min(batch, n - j), [&](int lo, int hi) {
                for (int r = lo; r < hi; ++r) {
                    int slot = (buf * batch + r) * width;
                    auto peak = gelu(in + slot, in + slot, width);
                    factors[j + r] = quantize(in + slot, out + slot, width, peak);
                }
            });
    }
    dma.wait();
    return dma.ok() && esp_cache_msync(acts, n * width * sizeof(T), ESP_CACHE_MSYNC_FLAG_DIR_M2C) == ESP_OK;
}

extern "C" void chibi_tap(float *, const float *, const float *);
extern "C" void chibi_taps7(float *, const float *, const float *, const float *const *);
extern "C" uint32_t chibi_copy_sum(float *, const float *, int);
extern "C" uint32_t chibi_center(float *, const float *, int);
extern "C" void chibi_affine(float *, const float *, const float *, const float *, int);

struct SpeechRows {
    float scale[192], offset[192], taps[7][192], bias[192];
    bool filter;

    void load(const string &at, bool depth) {
        filter = depth;
        const auto norm = at + (depth ? ".norm2" : ".norm1");
        tensor(norm + ".weight").row(0, scale);
        tensor(norm + ".bias").row(0, offset);
        if (depth) {
            tensor(at + ".depthwise.bias").row(0, bias);
            const auto w = tensor(at + ".depthwise.weight");
            for (int i = 0; i < 192; ++i) {
                float weights[7];
                w.row(i, weights);
                for (int k = 0; k < 7; ++k)
                    taps[k][i] = weights[k];
            }
        }
    }
    // The SIMD path needs 16-byte aligned coefficients. Both the tiled
    // and per-head paths borrow the same space above the two input rings
    // until weight decoding begins. Skip uninitialized taps for norm1.
    static constexpr int ringBytes = 2 * ringFloats * sizeof(float);
    const SpeechRows *stage() const {
        auto dest = static_cast<uint8_t *>(arena) + ringBytes;
        if (filter)
            return ::new (dest) SpeechRows(*this);
        auto local = ::new (dest) SpeechRows;
        local->filter = false;
        memcpy(local->scale, scale, sizeof(scale));
        memcpy(local->offset, offset, sizeof(offset));
        return local;
    }

    // Each worker owns a seven-frame ring, including up to three rows
    // from its neighbour on either side. Preserve tap and reduction order.
    template <class T>
    void pack(const Vec &x, T *acts, float *factors, int lo, int hi, float *scratch) const {
        auto ring = reinterpret_cast<float (*)[192]>(scratch);
        float *local = scratch + 7 * 192;
        const int n = x.size() / 192;
        const int radius = filter ? 3 : 0;
        int next = max(0, lo - radius);
        for (int j = lo; j < hi; ++j) {
            const int left = max(0, j - radius), right = min(n - 1, j + radius);
            for (; next <= right; ++next) {
                float *row = ring[next % 7];
                const float *src = x.data() + next * 192;
                if (((uintptr_t(src) | uintptr_t(scale)) & 15) == 0) {
                    float mean = fromBits(chibi_copy_sum(row, src, 48)) / 192;
                    float var = fromBits(chibi_center(row, &mean, 48));
                    float inv = 1.f / sqrtf(var / 192 + 1e-5f);
                    chibi_affine(row, scale, offset, &inv, 48);
                    continue;
                }
                memcpy(row, src, 192 * sizeof(float));
                float mean = 0, var = 0;
                for (int i = 0; i < 192; ++i)
                    mean += row[i];
                mean /= 192;
                for (int i = 0; i < 192; ++i) {
                    float v = row[i] - mean;
                    var += v * v;
                }
                float inv = 1.f / sqrtf(var / 192 + 1e-5f);
                for (int i = 0; i < 192; ++i)
                    row[i] = (row[i] - mean) * inv * scale[i] + offset[i];
            }
            if (filter && right - left == 6 && !(uintptr_t(taps) & 15)) {
                const float *input[7];
                for (int i = 0; i < 7; ++i)
                    input[i] = ring[(left + i) % 7];
                chibi_taps7(local, bias, taps[0], input);
            } else if (filter) {
                memcpy(local, bias, sizeof(bias));
                for (int k = left; k <= right; ++k) {
                    const float *row = ring[k % 7];
                    const float *tap = taps[k - j + 3];
                    if ((uintptr_t(tap) & 15) == 0)
                        chibi_tap(local, row, tap);
                    else
                        for (int i = 0; i < 192; ++i)
                            local[i] += row[i] * tap[i];
                }
            }
            factors[j] = quantize(filter ? local : ring[j % 7], acts + j * 192, 192);
        }
    }
};


// The whole INT8 project matrix fits alongside two sets of three
// floating-point inputs and two corresponding INT8 activation banks.
// GDMA fetches the next batch, CPU1 prepares this one, and CPU0 consumes
// the previous bank. No quantized activation needs to visit PSRAM.
static bool project640(const Vec &x, const Tensor &w, const Vec &bias, Vec &residual, int n) {
    using Work = Project640Scratch;
    constexpr int width = Work::width, cols = Work::cols, batch = Work::batch;
    if (arenaBytes < sizeof(Work) || n < 64 || !esp_ptr_dma_capable(arena) ||
        (uintptr_t(x.data()) & 63) || !esp_ptr_external_ram(x.data()))
        return false;
    auto table = tables[&w - tensors];
    auto &dma = transfers;
    if (table.peak < 0 || !dma.open() ||
        esp_cache_msync(const_cast<float *>(x.data()), x.size() * sizeof(float),
                        ESP_CACHE_MSYNC_FLAG_DIR_C2M) != ESP_OK)
        return false;
    auto &buf = *::new (arena) Work;
    auto rows = buf.rows;
    auto in = buf.in;
    auto acts = buf.acts;
    auto scales = buf.scales;
    auto pending = buf.pending;
    auto dots = buf.dots;
    float factors[2 * batch];
    worker->split(cols, [&](int lo, int hi) {
        if (table.weights >= 0)
            memcpy(rows + lo * width, packedFlash + table.weights + lo * width, (hi - lo) * width);
        for (int i = lo; i < hi; ++i) {
            float peak = peaksFlash[table.peak + i];
            if (table.weights < 0)
                unpackWeights(w, i, peak, rows + i * width, q3Codes);
            scales[i] = peak * (1.f / limitFor<int8_t>);
        }
    });
    auto fetch = [&](int bank, int j) {
        if (!dma.ok())
            return;
        for (int r = 0; r < batch && j + r < n; ++r)
            dma.add(x.data() + (j + r) * width, in + (bank * batch + r) * width, width * sizeof(float));
        dma.start();
    };
    auto apply = [&](int j, float scale, const int32_t *products) {
        auto out = residual.data() + j * cols;
        if (!((uintptr_t(out) | uintptr_t(bias.data())) & 15)) {
            chibi_accumulate4(products, scales, bias.data(), &scale, cols / 4, out);
            return;
        }
#pragma GCC unroll 4
        for (int i = 0; i < cols; ++i)
            out[i] += bias[i] + float(products[i]) * scales[i] * scale;
    };
    fetch(0, 0);
    for (int j = 0, bank = 0; j < n + batch; j += batch, bank ^= 1) {
        dma.wait();
        // Earlier rows already include the residual update. On a transfer
        // failure finish with CPU copies instead of restarting the layer.
        if (!dma.ok() && j < n)
            memcpy(in + bank * batch * width, x.data() + j * width, min(batch, n - j) * width * sizeof(float));
        fetch(bank ^ 1, j + batch);
        worker->split(2, [&](int lo, int hi) {
            if (!lo && j) {
                for (int r = 0; r < batch && j - batch + r < n; ++r) {
                    int slot = (bank ^ 1) * batch + r;
                    // Delay one residual update until the opposite bank
                    // is free. Drain every row locally in the last batch.
                    bool defer = Work::defer(j, r, n);
                    auto target = defer ? pending + (bank ^ 1) * cols : dots;
                    chibi_dot8_tile(acts + slot * width, rows, width, cols, target);
                    if (!defer)
                        apply(j - batch + r, factors[slot], target);
                }
            }
            if (hi == 2) {
                if (j >= 2 * batch)
                    apply(j - 2 * batch, factors[bank * batch], pending + bank * cols);
                for (int r = 0; r < batch && j + r < n; ++r) {
                    int slot = bank * batch + r;
                    auto src = in + slot * width;
                    uint32_t peak = gelu(src, src, width);
                    factors[slot] = quantize(src, acts + slot * width, width, peak);
                }
            }
        });
    }
    return true;
}

template <class T>
static void tile(const Vec &x, const Tensor &w, const Vec &bias, Vec &y, int n, int begin, int end,
                 bool activateInput, Vec *residual, const SpeechRows *prep) {
    alignas(16) float factors[maxFrames], scales[2][128];
    const auto [resident, overlap, banks, cols, batch] =
        tileLayout<T>(arenaBytes, n, w.width, w.rows, prep != nullptr);
    vector<T, TensorAllocator<T>> ext(resident ? 0 : n * w.width);
    auto rows = static_cast<T *>(arena);
    auto acts = resident ? rows + banks * cols * w.width : ext.data();
    if (prep) {
        if (size_t(banks * cols * w.width) * sizeof(T) >= SpeechRows::ringBytes + sizeof(SpeechRows))
            prep = prep->stage();
        worker->split(n, [&](int lo, int hi) {
            prep->pack(x, acts, factors, lo, hi, static_cast<float *>(arena) + (lo ? ringFloats : 0));
        });
    } else if (!beforePlayback || resident || !activateInput || w.width != 640 || n < 96 ||
               !streamGelu(x, acts, factors, n)) {
        worker->split(n, [&](int lo, int hi) {
            alignas(16) float local[1024];
            for (int j = lo; j < hi; ++j) {
                const float *src = x.data() + j * w.width;
                uint32_t peak = 0;
                if (activateInput) {
                    peak = gelu(src, local, w.width);
                    src = local;
                }
                factors[j] = quantize(src, acts + j * w.width, w.width, peak);
            }
        });
    }
    if (w.type == 3)
        q3Codes.build(data[w.region] + w.offset);
    const auto table = tables[&w - tensors];
    const auto peaks = table.peak < 0 ? nullptr : peaksFlash + table.peak;
    // The S16 kernel shifts each dot right by seven bits. Restore
    // that exact power of two once per weight row, including fallback.
    constexpr float restore = sizeof(T) == 1 ? 1.f : 128.f;
    auto decode = [&](int bank, int first, int lo, int hi) {
        if constexpr (sizeof(T) == 1) {
            if (table.weights >= 0) {
                memcpy(rows + (bank * cols + lo) * w.width,
                       packedFlash + table.weights + (first + lo) * w.width, (hi - lo) * w.width);
                for (int i = lo; i < hi; ++i)
                    scales[bank][i] = peaks[first + i] * (1.f / limitFor<T>);
                return;
            }
        }
        alignas(16) float unpacked[1024];
        for (int i = lo; i < hi; i++) {
            if (peaks) {
                const float peak = peaks[first + i];
                unpackWeights(w, first + i, peak, rows + (bank * cols + i) * w.width, q3Codes);
                scales[bank][i] = peak * (1.f / limitFor<T>) * restore;
                continue;
            }
            w.row(first + i, unpacked);
            scales[bank][i] = quantize(unpacked, rows + (bank * cols + i) * w.width, w.width) * restore;
        }
    };
    auto dot = [&](int bank, const T *a, int count, int32_t *dst) {
        auto weights = rows + bank * cols * w.width;
        if constexpr (sizeof(T) == 1)
            chibi_dot8_tile(a, weights, w.width, count, dst);
        else
            chibi_dot16_tile(a, weights, w.width, count, dst);
    };
    auto store = [&](int bank, int j, int first, int count, const int32_t *dots) {
        auto out = (residual ? residual->data() : y.data()) + j * w.rows + first;
        auto b = bias.data() + first;
        if (!(count & 3) && !((uintptr_t(out) | uintptr_t(b)) & 15)) {
            auto apply = residual ? chibi_accumulate4 : chibi_store4;
            apply(dots, scales[bank], b, factors + j, count / 4, out);
            return;
        }
        const float scale = factors[j];
        auto value = [&](int i) {
            return b[i] + float(dots[i]) * scales[bank][i] * scale;
        };
        if (residual) {
#pragma GCC unroll 4
            for (int i = 0; i < count; ++i)
                out[i] += value(i);
        } else {
#pragma GCC unroll 4
            for (int i = 0; i < count; ++i)
                out[i] = value(i);
        }
    };
    auto product = [&](int bank, int first, int count) {
        alignas(16) T local[1024];
        int32_t dots[128];
        for (int j = 0; j < n; ++j) {
            const T *a = acts + j * w.width;
            if (!resident) {
                memcpy(local, a, w.width * sizeof(T));
                a = local;
            }
            dot(bank, a, count, dots);
            store(bank, j, first, count, dots);
        }
    };
    auto &writer = transfers;
    bool scatter = false;
    int chunk = batch;
    if (beforePlayback && batch >= 12 && !residual && !begin && !end && n >= 96 && w.width == 192 &&
        (w.rows == 640 || w.rows == 576) && !(cols % 16) && !(uintptr_t(y.data()) % 64) &&
        esp_ptr_external_ram(y.data()) && esp_ptr_dma_capable(rows) && writer.open()) {
        // Every cache line is fully overwritten. Evict any stale CPU copy
        // before starting, and invalidate again before the first CPU read.
        scatter = esp_cache_msync(y.data(), y.size() * sizeof(float),
                                  ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_INVALIDATE) == ESP_OK;
        if (scatter)
            chunk = scatterRows(batch);
    }
    auto streamProduct = [&](int first, int count) {
        auto base = reinterpret_cast<int32_t *>(rows + (cols + (resident ? n : 0)) * w.width);
        // CPU0 uses the current bank. CPU1 fills the next input bank
        // from PSRAM and consumes the previous batch of dot products.
        auto inputs = reinterpret_cast<T *>(base + 2 * batch * cols);
        auto stage = [&](int buf, int j) {
            if (!resident && j < n)
                memcpy(inputs + buf * chunk * w.width, acts + j * w.width,
                       min(chunk, n - j) * w.width * sizeof(T));
        };
        if (scatter) {
            // Split two dot banks into three smaller banks. Compute batch
            // j while CPU1 scales j-1 in place and GDMA writes j-2.
            // Finish the transfer before either core can reuse that bank.
            alignas(16) float cachedBias[128];
            memcpy(cachedBias, bias.data() + first, count * sizeof(float));
            stage(0, 0);
            worker->stages((n + chunk - 1) / chunk + 1, [&](int step, int lo, int hi) {
                const int j = step * chunk, buf = step % 3;
                const int length = clamp(n - j, 0, chunk);
                const auto range = scatterRange<T>(length, step, resident, lo, hi);
                for (int r = range.first; r < range.last; ++r)
                    dot(0, resident ? acts + (j + r) * w.width : inputs + (buf * chunk + r) * w.width,
                        count, base + (buf * chunk + r) * cols);
                if (hi == 2)
                    stage((buf + 1) % 3, j + chunk);
                if (hi == 2 && j >= chunk) {
                    const int prev = j - chunk, len = min(chunk, n - prev);
                    auto bank = base + ((buf + 2) % 3) * chunk * cols;
                    for (int r = 0; r < len; ++r) {
                        auto row = bank + r * cols;
                        chibi_store4(row, scales[0], cachedBias, factors + prev + r, count / 4,
                                     reinterpret_cast<float *>(row));
                    }
                    if constexpr (sizeof(T) == 1) {
                        // While the preceding transfer is in flight, do a
                        // bounded amount of work proportional to the tile.
                        if (step > 1 && sourceJob && lo)
                            sourceJob->advance(count * len / 160);
                    }
                    writer.wait();
                    if (writer.ok()) {
                        for (int r = 0; r < len; ++r)
                            writer.add(bank + r * cols, y.data() + (prev + r) * w.rows + first, count * 4);
                        writer.start();
                    }
                }
            });
            writer.wait();
            if (writer.ok())
                return;
            // Recompute the incomplete column range on the CPU. Earlier
            // batches are complete, and the input rows are still intact.
            scatter = false;
            chunk = batch;
            if (esp_cache_msync(y.data(), y.size() * sizeof(float), ESP_CACHE_MSYNC_FLAG_DIR_M2C) != ESP_OK) {
                cancelled = true;
                return;
            }
        }
        stage(0, 0);
        // The extra iteration drains the last bank. stages() joins before
        // each swap and its single-task fallback executes both branches.
        worker->stages((n + batch - 1) / batch + 1, [&](int step, int lo, int hi) {
            const int j = step * batch, buf = step & 1;
            if (lo == 0) {
                for (int r = 0; r < batch && j + r < n; ++r) {
                    const T *a = resident ? acts + (j + r) * w.width
                                          : inputs + (buf * batch + r) * w.width;
                    dot(0, a, count, base + (buf * batch + r) * cols);
                }
            }
            if (hi == 2)
                stage(buf ^ 1, j + batch);
            if (hi == 2 && j >= batch) {
                const int prev = j - batch;
                for (int r = 0; r < batch && prev + r < n; ++r)
                    store(0, prev + r, first, count, base + ((buf ^ 1) * batch + r) * cols);
            }
        });
    };
    int bank = 0;
    if (!end)
        end = w.rows;
    for (int first = begin; first < end; first += cols) {
        if (checkpoint())
            return;
        int count = min(cols, end - first);
        if (!overlap || first == begin)
            worker->split(count, [&](int lo, int hi) { decode(bank, first, lo, hi); });
        if (batch >= 4)
            streamProduct(first, count);
        else if (overlap && first + cols < end) {
            // CPU1 starts decoding the next bank. When CPU0 finishes
            // its products it helps with any remaining four-row groups.
            // Only ownership needs an atomic counter. split() joins both
            // workers before the new weights and scales are consumed.
            const int next = min(cols, end - first - cols);
            int cursor = 0;
            worker->split(2, [&](int lo, int) {
                if (lo == 0)
                    product(bank, first, count);
                for (;;) {
                    const int row = __atomic_fetch_add(&cursor, 4, __ATOMIC_RELAXED);
                    if (row >= next)
                        break;
                    decode(bank ^ 1, first + cols, row, min(row + 4, next));
                }
            });
            bank ^= 1;
        } else
            product(bank, first, count);
    }
    if (scatter && esp_cache_msync(y.data(), y.size() * sizeof(float), ESP_CACHE_MSYNC_FLAG_DIR_M2C) != ESP_OK) {
        checkpoint("CHIBI:transfer_failed");
        cancelled = true;
    }
}
#else
struct SpeechRows;
#endif
static Vec linear(const Vec &x, const string &name, int begin = 0, int end = 0,
                  bool activateInput = false, Vec *residual = nullptr, const SpeechRows *prep = nullptr) {

    bool proj = name.ends_with("in_proj");
    const auto key = name + (proj ? "_weight" : ".weight");
    const auto &w = tensor(key);
    int n = x.size() / w.width;
    // Only the known 192/640-wide speech projections below can add
    // directly to a residual. The block and scalar paths materialize y.
    Vec y(residual ? 0 : n * w.rows), bias(w.rows, 0.f);
    if (begin || end)
        fill(y.begin(), y.end(), 0.f);
    if (name != "yembed.1")
        tensor(name + (proj ? "_bias" : ".bias")).row(0, bias.data());
#ifdef ESP_PLATFORM
    if (w.width % 32 == 0 && w.width <= 1024 && n > 0) {
        if (arena && n <= maxFrames) {
            const bool q4 = w.type == 4 && !begin && !end;
            if (q4 && kernel == Kernel::Block)
                block8(x, w, bias, y, n);
            // Keep the duration and F0 path at the reference precision.
            else if (q4 && kernel == Kernel::Mixed && name.starts_with("tacoustic_stack.")) {
                const bool fused = activateInput && residual && w.width == Project640Scratch::width &&
                                   w.rows == Project640Scratch::cols && project640(x, w, bias, *residual, n);
                if (!fused)
                    tile<int8_t>(x, w, bias, y, n, begin, end, activateInput, residual, prep);
            } else
                tile<int16_t>(x, w, bias, y, n, begin, end, activateInput, residual, prep);
            if (cancelled)
                fill(y.begin(), y.end(), 0.f);
            return y;
        }
    }
#endif
#ifdef ESP_PLATFORM
    // The frame position and melody projections have just three inputs.
    // Write consecutive outputs instead of revisiting 192 PSRAM cache lines
    // per frame. Keep the scalar accumulation order, including the bias.
    if (w.width == 3 && w.rows == 192 && !begin && !end && !residual && !activateInput) {
        if (arena && !(uintptr_t(y.data()) & 15)) {
            // Interleave bias and three columns for four outputs at
            // a time. Both workers read this small table from SRAM.
            auto table = static_cast<float *>(arena);
            for (int i = 0; i < 192; ++i) {
                float row[3];
                w.row(i, row);
                auto dst = table + (i / 4) * 16 + i % 4;
                dst[0] = bias[i];
                for (int k = 0; k < 3; ++k)
                    dst[4 + 4 * k] = row[k];
            }
            worker->split(n, [&](int lo, int hi) {
                for (int j = lo; j < hi; ++j)
                    chibi_project3(y.data() + j * 192, x.data() + j * 3, table);
            });
            return y;
        }
        float coeff[192][3];
        for (int i = 0; i < 192; ++i)
            w.row(i, coeff[i]);
        worker->split(n, [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j) {
                const float *a = x.data() + j * 3;
                for (int i = 0; i < 192; ++i) {
                    float v = bias[i];
                    for (int k = 0; k < 3; ++k)
                        v += coeff[i][k] * a[k];
                    y[j * 192 + i] = v;
                }
            }
        });
        return y;
    }
#endif
    // Residual fusion is only selected for the tiled path.
    if (residual || activateInput || prep) {
        cancelled = true;
        return {};
    }
    // Expand a single output row, then reuse it across all input positions.
    if (!end)
        end = w.rows;
    alignas(16) float row[1024];
    for (int i = begin; i < end; ++i) {
        if (!(i % 32) && checkpoint()) {
            fill(y.begin(), y.end(), 0.f);
            break;
        }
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
static void norm(Vec &x, const string &name, const Vec *input = nullptr) {
    const auto &src = input ? *input : x;
    auto scale = tensor(name + ".weight");
    int d = scale.width;
#ifdef ESP_PLATFORM
    // Standalone normalization has no active projection banks. Reuse
    // the first two rows of the arena for aligned, shared coefficients.
    if (arena && d > 0 && d <= 256 && !(d & 3) && !(uintptr_t(src.data()) & 15)) {
        auto weight = static_cast<float *>(arena);
        auto bias = weight + d;
        scale.row(0, weight);
        tensor(name + ".bias").row(0, bias);
        worker->split(x.size() / d, [&](int lo, int hi) {
            alignas(16) float row[256];
            for (int j = lo; j < hi; ++j) {
                float mean = fromBits(chibi_copy_sum(row, src.data() + j * d, d / 4)) / d;
                float variance = fromBits(chibi_center(row, &mean, d / 4));
                float inv = 1.f / sqrtf(variance / d + 1e-5f);
                chibi_affine(row, weight, bias, &inv, d / 4);
                memcpy(x.data() + j * d, row, d * sizeof(float));
            }
        });
        return;
    }
#endif
    Vec w(d), b(d);
    scale.row(0, w.data());
    tensor(name + ".bias").row(0, b.data());
    auto run = [&](int start, int end) {
        for (int i = start * d; i < end * d; i += d) {
            float mean = 0, var = 0;
            float local[256];
            const float *row = src.data() + i;
            if (d <= 256) {
                memcpy(local, row, d * sizeof(float));
                row = local;
            }
            for (int k = 0; k < d; ++k)
                mean += row[k];
            mean /= d;
            for (int k = 0; k < d; ++k) {
                float v = row[k] - mean;
                var += v * v;
            }
            float inv = 1.f / sqrtf(var / d + 1e-5f);
            for (int k = 0; k < d; ++k)
                x[i + k] = (row[k] - mean) * inv * w[k] + b[k];
        }
    };
#ifdef ESP_PLATFORM
    worker->split(x.size() / d, run);
#else
    run(0, x.size() / d);
#endif
}
#ifdef ESP_PLATFORM
// Keep the original exp approximation and summation order. The S3 loop
// consumes the maximum and returns the sum through the same parameter.
static float softmaxWeights(float *row, int count, float peak) {
    // The score rows are padded to a multiple of four for the value
    // product. A masked final partner writes zero into the first pad.
    alignas(16) static DRAM_ATTR const float constants[] = {
        -1.44269504f, .69314718f, 1.f / 5040, -5040.f,
        1.f / 720, 1.f / 720, 1.f / 120, 1.f / 120,
        1.f / 24, 1.f / 24, 1.f / 6, 1.f / 6,
        .5f, .5f, 1.f, 1.f};
    if (count & 1)
        row[count] = -INFINITY;
    chibi_softmax(row, (count + 1) / 2, &peak, constants);
    return 1.f / peak;
}
static float normalizeScores(float *row, int m) {
    const int whole = m & ~3;
    float peak = whole ? fromBits(chibi_peak(row, whole / 4)) : -1e30f;
    for (int j = whole; j < m; ++j)
        peak = max(peak, row[j]);
    return softmaxWeights(row, m, peak);
}

// Project one acoustic attention head at a time. Keep K and V in their
// final SRAM layout, then make two Q rows as the dot kernel needs them.
struct HeadProjection {
    static constexpr int minFrames = 96, width = headWidth, channels = headChannels;
    const Tensor &w;
    vector<int8_t, TensorAllocator<int8_t>> inputs;
    unique_ptr<int8_t, decltype(&free)> bank{nullptr, &free};
    int8_t *weights = nullptr;
    alignas(16) float bias[3 * width], scales[headWeightRows], factors[maxFrames];

    HeadProjection(const Vec &x, const string &name, const SpeechRows &prep, const Tensor &weight)
        : w(weight), inputs(x.size()) {
        // Leave space for phase rows in the arena when a separate bank fits.
        const int frames = x.size() / width;
        const int spare = spareHeadRows(frames, arenaBytes);
        constexpr int caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
        if (spare < frames + headWeightRows && heap_caps_get_free_size(caps) >= headWeightBytes + 16 * 1024)
            bank.reset(static_cast<int8_t *>(heap_caps_aligned_alloc(16, headWeightBytes, caps)));
        if (bank)
            weights = bank.get();
        else if (spare >= headWeightRows)
            weights = static_cast<int8_t *>(arena) + arenaBytes - headWeightBytes;
        else
            return;
        tensor(name + ".bias").row(0, bias);
        static_assert(2 * minFrames * headWidth >= SpeechRows::ringBytes + sizeof(SpeechRows));
        const auto *local = prep.stage();
        worker->split(frames, [&](int lo, int hi) {
            local->pack(x, inputs.data(), factors, lo, hi, static_cast<float *>(arena) + (lo ? ringFloats : 0));
        });
    }

    void load(int head, int first, int count) {
        const auto peaks = peaksFlash + tables[&w - tensors].peak;
        worker->split(count * channels, [&](int lo, int hi) {
            for (int r = lo; r < hi; ++r) {
                int id = projectionRow(head, first, r);
                unpackWeights(w, id, peaks[id], weights + r * width, q3Codes);
                scales[r] = peaks[id] * (1.f / limitFor<int8_t>);
            }
        });
    }

    void project(float *out, int j, int head, int first, int count) const {
        alignas(16) int8_t a[width];
        alignas(16) int32_t dots[2 * channels];
        memcpy(a, inputs.data() + j * width, width);
        chibi_dot8_tile(a, weights, width, count * channels, dots);
        for (int block = 0; block < count; ++block)
            chibi_store4(dots + block * channels, scales + block * channels,
                         bias + (first + block) * width + head, factors + j, channels / 4, out + block * channels);
    }
};
#endif
static Vec attention(const Vec &x, const string &name, bool speech, const Vec *memory = nullptr,
                     Vec *residual = nullptr, const SpeechRows *prep = nullptr,
                     Vec *cached = nullptr, int offset = 0) {
    int d = speech ? 192 : 256, h = d / 4, n = x.size() / d, m = memory ? memory->size() / d : n;
    string input = name + (speech ? ".qkv" : ".in_proj");
    Vec owned, cross;
    if (cached)
        m = cached->size() / (3 * d);
    Vec mixed(n * d), scores(m);
#ifdef ESP_PLATFORM
    unique_ptr<HeadProjection> direct;
    if (!cached && !memory && !offset && prep && speech && kernel == Kernel::Mixed && beforePlayback &&
        phaseTable && arena && n >= HeadProjection::minFrames && n <= maxFrames &&
        name.starts_with("tacoustic_stack.") && spareHeadRows(n, arenaBytes) >= 0 &&
        !(uintptr_t(mixed.data()) & 7)) {
        const string weightName = input + ".weight";
        const auto &w = tensor(weightName);
        const auto &table = tables[&w - tensors];
        if (w.width == headWidth && w.rows == 3 * headWidth && w.type == 4 && table.peak >= 0 &&
            table.weights < 0) {
            direct = make_unique<HeadProjection>(x, input, *prep, w);
            if (!direct->weights)
                direct.reset();
        }
    }
    const bool projectAll = !cached && !direct;
#else
    const bool projectAll = !cached;
#endif
    if (projectAll)
        owned = linear(x, input, 0, memory ? d : 0, false, nullptr, prep);
    Vec &q = cached ? *cached : owned;
    if (memory)
        cross = linear(*memory, input, d);
    {
        const Vec &kv = memory ? cross : q;
#ifdef ESP_PLATFORM
        const bool packRotary = speech && phaseTable && m <= maxFrames && arena &&
                                size_t((m + 3) & ~3) * h * sizeof(float) <= arenaBytes;
#endif
        if (speech) {
            // Host and low-memory fallback. With no phase table the same
            // angles are computed directly for each position.
            auto rotate = [&](int lo, int hi) {
                for (int i = lo; i < hi; ++i)
                    for (int j = 0; j < 2 * d; j += h)
                        for (int k = 0; k < h; k += 2) {
                            float c, sn;
#ifdef ESP_PLATFORM
                            if (phaseTable && m <= maxFrames) {
                                c = phaseTable[i * h + k];
                                sn = phaseTable[i * h + k + 1];
                            } else
#endif
                            {
                                float angle = i * powf(1e4f, -float(k) / h);
                                c = cosf(angle);
                                sn = sinf(angle);
                            }
                            float *p = q.data() + i * 3 * d + j + k;
                            float a = p[0], b = p[1];
                            p[0] = a * c - b * sn;
                            p[1] = a * sn + b * c;
                        }
            };
#ifdef ESP_PLATFORM
            if (!packRotary)
                worker->split(n, rotate);
#else
            rotate(0, n);
#endif
        }
#ifdef ESP_PLATFORM
        // Process one head at a time. Pack keys by token and values by channel
        // so both products can use aligned contiguous dot products in SRAM.
        int stride = (m + 3) & ~3;
        size_t bytes = 2 * stride * h * sizeof(float);
        if (arena && bytes / 2 > arenaBytes && m <= maxFrames) {
            // A long reply can exceed the largest contiguous SRAM block
            // after ASR. Tile whole dot products so reductions never change.
            auto tile = static_cast<float *>(arena);
            const int keysPerTile = arenaBytes / (sizeof(float) * h);
            const int channelsPerTile = arenaBytes / (sizeof(float) * stride);
            const float scale = 1.f / sqrtf(float(h));
            // Even the fragmented-heap fallback needs eight-byte
            // alignment for the two-score softmax loads and stores.
            Vec storage(n * stride + 1, 0.f), inv(n);
            float *probs = storage.data() + ((uintptr_t(storage.data()) & 7) != 0);
            for (int head = 0; head < d; head += h) {
                for (int j = 0; j < m; j += keysPerTile) {
                    if (checkpoint())
                        return Vec(mixed.size(), 0.f);
                    int count = min(m - j, keysPerTile);
                    for (int r = 0; r < count; r++)
                        memcpy(tile + r * h, kv.data() + (j + r) * 3 * d + d + head, h * sizeof(float));
                    worker->split(n, [&](int lo, int hi) {
                        alignas(16) float query[64];
                        for (int i = lo; i < hi; i++) {
                            memcpy(query, q.data() + i * 3 * d + head, h * sizeof(float));
                            chibi_attention_tile(query, tile, h, count, probs + i * stride + j,
                                                 &scale);
                        }
                    });
                }
                worker->split(n, [&](int lo, int hi) {
                    for (int i = lo; i < hi; i++) {
                        auto row = probs + i * stride;
                        inv[i] = softmaxWeights(row, m, *max_element(row, row + m));
                    }
                });
                for (int k = 0; k < h; k += channelsPerTile) {
                    if (checkpoint())
                        return Vec(mixed.size(), 0.f);
                    int count = min(h - k, channelsPerTile);
                    for (int j = 0; j < stride; j++)
                        for (int r = 0; r < count; r++)
                            tile[r * stride + j] = j < m ? kv[j * 3 * d + 2 * d + head + k + r] : 0.f;
                    worker->split(n, [&](int lo, int hi) {
                        alignas(16) float row[maxFrames + 4];
                        for (int i = lo; i < hi; i++) {
                            memcpy(row, probs + i * stride, stride * sizeof(float));
                            float factor = inv[i];
                            chibi_attention_tile(row, tile, stride, count, mixed.data() + i * d + head + k,
                                                 &factor);
                        }
                    });
                }
            }
        } else if (arena && m <= maxFrames) {
            // Fragmented SRAM may not fit both matrices contiguously.
            // Hold all values together, splitting keys only between complete
            // rows. Fall back to the two-pass path when the second block
            // cannot be allocated. No dot product changes reduction order.
            const int room = int(arenaBytes / (h * sizeof(float))) - stride;
            const int extra = max(0, m - room);
            unique_ptr<float, decltype(&free)> tail(
                extra ? static_cast<float *>(heap_caps_aligned_alloc(
                            16, extra * h * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT))
                      : nullptr,
                &free);
            const bool separate = extra && !tail;
            const int first = separate ? m : m - extra;
            Vec saved(separate ? n * stride : 0), inverse(separate ? n : 0);
            auto values = static_cast<float *>(arena);
            auto keys = separate ? values : values + stride * h;

            // Reuse the space past complete K and V banks for the phase
            // rows shared by the four heads. Partial copies are sufficient.
            // Center the cached range so each worker sees a similar
            // number of phase rows that still require PSRAM reads.
            const int reserved = direct && !direct->bank ? headWeightRows : 0;
            const int localRows = packRotary ? clamp(room - stride - reserved, 0, m) : 0;
            float *local = localRows ? keys + stride * h : nullptr;
            const int phaseStart = (m - localRows) / 2;
            if (localRows)
                memcpy(local, phaseTable + phaseStart * h, localRows * h * sizeof(float));
            auto phaseAt = [&](int pos) {
                const int idx = pos - phaseStart;
                return unsigned(idx) < unsigned(localRows) ? local + idx * h : phaseTable + pos * h;
            };
            // Rotate on the way into SRAM, avoiding a PSRAM round trip for Q and K.
            auto pack = [&](float *dst, const float *src, int pos) {
                if (!packRotary) {
                    memcpy(dst, src, h * sizeof(float));
                    return;
                }
                const float *phase = phaseAt(pos);
                if (h == 48 && ((uintptr_t(dst) | uintptr_t(src) | uintptr_t(phase)) & 15) == 0) {
                    chibi_rotate48(dst, src, phase);
                    return;
                }
                for (int k = 0; k < h; k += 2) {
                    const float a = src[k], b = src[k + 1];
                    const float c = phase[k], sn = phase[k + 1];
                    dst[k] = a * c - b * sn;
                    dst[k + 1] = a * sn + b * c;
                }
            };
            const float attScale = 1.f / sqrtf(float(h));
            // Both padded banks must fit. Keep the split-bank and small
            // input paths below for fragmented SRAM and unaligned rows.
            const bool paired = packRotary && h == 48 && room >= stride && m >= 64 && n >= 8 &&
                                !(uintptr_t(mixed.data()) & 7) &&
                                (direct || ((uintptr_t(q.data()) | uintptr_t(kv.data())) & 15) == 0);
            for (int head = 0; head < d; head += h) {
                if (paired) {
                    static_assert(maxFrames % 4 == 0);
                    const float scales[2] = {attScale, attScale};
                    if (direct)
                        direct->load(head, 1, 2);
                    worker->split((m + 1) / 2, [&](int lo, int hi) {
                        for (int r = lo; r < hi; ++r) {
                            const int j = 2 * r;
                            const int next = min(j + 1, m - 1);
                            alignas(16) float localKV[2][2 * headChannels];
                            const float *a, *b;
                            if (direct) {
                                direct->project(localKV[0], j, head, 1, 2);
                                direct->project(localKV[1], next, head, 1, 2);
                                a = localKV[0];
                                b = localKV[1];
                            } else {
                                a = kv.data() + j * 3 * d + d + head;
                                b = kv.data() + next * 3 * d + d + head;
                            }
                            chibi_rotate_pair48(keys + j * h, a, b, phaseAt(j), phaseAt(next));
                            // Store two consecutive time steps for each channel pair.
                            auto v = values + pairedOffset(j, stride);
                            const int valueOffset = direct ? h : d;
                            chibi_zip_values48(v, a + valueOffset, b + valueOffset, stride * 2 * sizeof(float));
                        }
                    });
                    if (direct)
                        direct->load(head, 0, 1);
                    // The value product includes all padded lanes, even on odd tails.
                    if (m & 3)
                        for (int k = 0; k < h; k += 2)
                            for (int j = m; j < stride; ++j) {
                                const int idx = k * stride + pairedOffset(j, stride);
                                values[idx] = values[idx + 2] = 0;
                            }
                    if (checkpoint())
                        return Vec(mixed.size(), 0.f);
                    worker->split((n + 1) / 2, [&](int lo, int hi) {
                        alignas(16) float weights[2][maxFrames], zipped[2 * maxFrames];
                        for (int r = lo; r < hi; ++r) {
                            const int i = r * 2;
                            // Repeat a final unpaired query. Both results then write
                            // identical bits to the same destination in this worker.
                            const int second = min(i + 1, n - 1);
                            if (direct) {
                                direct->project(weights[0], i, head, 0, 1);
                                direct->project(weights[1], second, head, 0, 1);
                                chibi_rotate_pair48(zipped, weights[0], weights[1], phaseAt(i), phaseAt(second));
                            } else {
                                const auto src = q.data() + head;
                                chibi_rotate_pair48(zipped, src + (i + offset) * 3 * d,
                                                    src + (second + offset) * 3 * d,
                                                    phaseAt(i + offset), phaseAt(second + offset));
                            }
                            float *out[2] = {weights[0], weights[1]};
                            chibi_dot2x2(zipped, keys, 12, (m + 1) / 2, out, scales);
                            float inv[2];
                            for (int t = 0; t < 2; ++t) {
                                auto row = weights[t];
                                inv[t] = normalizeScores(row, m);
                                for (int j = m; j < stride; ++j)
                                    row[j] = 0;
                            }
                            chibi_zip(zipped, weights[0], weights[1], stride / 4);
                            float *dst[2] = {mixed.data() + i * d + head, mixed.data() + second * d + head};
                            chibi_dot2x2(zipped, values, stride / 4, 24, dst, inv);
                        }
                    });
                    continue;
                }
                worker->split(m, [&](int lo, int hi) {
                    for (int j = lo; j < hi; ++j) {
                        auto src = kv.data() + j * 3 * d + d + head;
                        auto keyRow = j < first ? keys + j * h : tail.get() + (j - first) * h;
                        pack(keyRow, src, j);
                        if (!separate) {
#pragma GCC unroll 4
                            for (int k = 0; k < h; ++k)
                                values[k * stride + j] = src[d + k];
                        }
                    }
                });
                if (!separate)
                    for (int k = 0; k < h; ++k)
                        for (int j = m; j < stride; ++j)
                            values[k * stride + j] = 0;
                if (checkpoint())
                    return Vec(mixed.size(), 0.f);
                worker->split(n, [&](int lo, int hi) {
                    alignas(16) float weights[maxFrames + 4]{}, query[64];
                    for (int i = lo; i < hi; ++i) {
                        pack(query, q.data() + (i + offset) * 3 * d + head, i + offset);
                        if (first)
                            chibi_attention_tile(query, keys, h, first, weights, &attScale);
                        if (tail)
                            chibi_attention_tile(query, tail.get(), h, extra, weights + first, &attScale);
                        const float inv = normalizeScores(weights, m);
                        if (separate) {
                            memcpy(saved.data() + i * stride, weights, stride * sizeof(float));
                            inverse[i] = inv;
                            continue;
                        }
                        auto dst = mixed.data() + i * d + head;
                        chibi_attention_tile(weights, values, stride, h, dst, &inv);
                    }
                });
                if (separate) {
                    if (checkpoint())
                        return Vec(mixed.size(), 0.f);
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
                            chibi_attention_tile(weights, values, stride, h, dst, &inv);
                        }
                    });
                }
            }
        } else
#endif
        {
            fill(mixed.begin(), mixed.end(), 0.f);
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
    }
#ifdef ESP_PLATFORM
    direct.reset(); // Release the bank before the output projection borrows SRAM.
#endif
    return linear(mixed, name + (speech ? ".out" : ".out_proj"), 0, 0, false, residual);
}

static void activate(Vec &x, bool speech) {

#ifdef ESP_PLATFORM
    if (speech) {
        initActivation();
        worker->split(x.size(), [&](int lo, int hi) {
            gelu(x.data() + lo, x.data() + lo, hi - lo);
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
            if (lo == -3 && hi == 3) {
                const float *a = x.data() + j;
                for (int i = 0; i < 192; ++i) {
                    float v = b[i];
#pragma GCC unroll 7
                    for (int k = -3; k <= 3; ++k)
                        v += a[i + k * 192] * taps[i][k + 3];
                    y[j + i] = v;
                }
                continue;
            }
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
// Keep all keys and values until the last query. Only the final acoustic
// block can be split: every earlier layer feeds full-sentence attention.
struct AcousticTail {
    Vec x, qkv;
    string block;
    int attended = 0;
};
#ifdef ESP_PLATFORM
static void feedForward(Vec &x, const string &at, SpeechRows &prep) {
    prep.load(at, true);
    auto expanded = linear(x, at + ".expand", 0, 0, false, nullptr, &prep);
    initActivation();
    linear(expanded, at + ".project", 0, 0, true, &x);
}
#endif
static void stack(Vec &x, const string &name, int layers, const Vec *memory = nullptr,
                  AcousticTail *pending = nullptr) {
    bool speech = name[0] == 't';
    for (int i = 0; i < layers; ++i) {
        if (checkpoint())
            return;
        string at = name + (speech ? ".blocks." : ".layers.") + to_string(i);
#ifdef ESP_PLATFORM
        // Only the tiled speech projections consume a fused 192-channel input.
        if (speech && arena && kernel != Kernel::Block && !x.empty() && x.size() / 192 <= maxFrames) {
            unique_ptr<SpeechRows> prep(new SpeechRows);
            prep->load(at, false);
            // Split only on the fast RoPE path with both K and V in SRAM.
            // Keep the original schedule if memory or playback margin is tight.
            const size_t stride = (x.size() / 192 + 3) & ~size_t(3);
            if (pending && i + 1 == layers && kernel == Kernel::Mixed && phaseTable &&
                stride * 2 * 48 * sizeof(float) <= arenaBytes &&
                heap_caps_get_free_size(MALLOC_CAP_SPIRAM) >= 3 * 1024 * 1024) {
                pending->block = at;
                pending->qkv = linear(x, at + ".attention.qkv", 0, 0, false, nullptr, prep.get());
                pending->x = std::move(x);
                return;
            }
            attention(x, at + ".attention", true, nullptr, &x, prep.get());
            if (cancelled)
                return;
            feedForward(x, at, *prep);
            continue;
        }
#endif
        Vec y(x.size());
        norm(y, at + ".norm1", &x);
        add(x, attention(y, at + (speech ? ".attention" : ".self_attn"), speech));
        if (memory) {
            norm(y, at + ".norm2", &x);
            add(x, attention(y, at + ".multihead_attn", false, memory));
        }
        norm(y, at + (memory ? ".norm3" : ".norm2"), &x);
        if (cancelled)
            return;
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
using Input = SentenceTail;

// The conversation engine supplies phonetic kana separately from the LCD
// caption. Keep the contextual encoder and the accent/pitch heads.
static bool readText(const string &text, Input &out, const char *caption, size_t *cut) {
    vector<int> chars;
    vector<string> reading;
    size_t boundaryChar = 0, boundaryMora = 0;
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
            if (phonetic && cut && c == "。" && !boundaryChar)
                boundaryChar = reading.size();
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
        if (cut && i + 1 == boundaryChar)
            boundaryMora = ids.size();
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
            // The first part must finish before it plays. Avoid repeating
            // setup work for tiny tails, or waiting on an oversized part.
            if (pause && cut && size_t(end) == boundaryMora &&
                boundaryMora >= 3 && boundaryMora <= 8 && ids.size() >= 10 &&
                ids.size() - boundaryMora >= 5 && ids.size() - boundaryMora <= 10)
                *cut = out.ids.size();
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

#ifdef K151_DISTILLED
bool synthesize(const char *text, int16_t *pcm, size_t &samples, Progress progress, const char *caption,
                float speed, Stream stream, void *context, SentenceTail *) {
    notify = progress;
    cancelled = false;
    samples = 0;
#ifdef ESP_PLATFORM
    notifyAt = 0;
    beforePlayback = true;
#endif
    Mapping map;
    if (!map.open()) { checkpoint("CHIBI:bad_weights"); return false; }
    Input input;
    {
#ifdef ESP_PLATFORM
        Scratch scratch;
        Worker aux;
        worker = &aux;
        struct ResetWorker { ~ResetWorker() { worker = nullptr; } } resetWorker;
#endif
        if (!readText(text, input, caption, nullptr)) return false;
    }
    if (input.ids.size() > 96 || input.ids.size() != input.pitch.size()) return false;
    const char *hex = "0123456789abcdef";
    string phones = "S ";
    for (size_t j=0;j<input.ids.size();++j) {
        unsigned v = 4*input.ids[j] + input.pitch[j];
        if (v>=212) return false;
        phones += hex[v/16]; phones += hex[v%16];
    }
    char info[48];
    if (checkpoint("CHIBI:distill")) return false;
    int n = student_render(reinterpret_cast<const int8_t *>(data[0]),
                           reinterpret_cast<const int8_t *>(data[2]), phones.c_str(), speed,
                           pcm, 256 * maxFrames);
    if (n <= 0) {
        checkpoint(n == -1 ? "ERROR:workspace" : "ERROR:student");
        return false;
    }
    snprintf(info, sizeof info, "CHIBI_FRAMES:%d", n / 256);
    if (checkpoint(info)) return false;
    if (stream && !stream(context, n, n)) return false;
    samples = n;
    return true;
}
#else
static Vec durationLayer(const Vec &x, int d, int which) {
    string suffix = to_string(which);
    Vec padded(x.size() + 2 * d, 0.f);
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
#ifdef ESP_PLATFORM
    SourceJob source;
#endif
    Vec f0, harmonic, noise;
    AcousticTail pending;
    int lead, trail;
};
static bool predict(const Input &in, Spectrum &spec, float speed, bool streaming, SentenceTail *tail) {
    const int voice = speakerIndex;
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
    if (tail) tail->frames = int(owner.size());
    string info = "CHIBI_FRAMES:" + to_string(owner.size());
    if (checkpoint(info.c_str()))
        return false;
    auto x = linear(pos, "tframe_position");
    speaker = embeddings("tframe_voices", {voice});
    // Add the speaker once per phoneme. The duration predictor has
    // finished with hidden, so the frame loop can reuse those rows.
    for (size_t i = 0; i < hidden.size(); ++i)
        hidden[i] += speaker[i % 192];
    auto addVoice = [&](int lo, int hi) {
        for (int j = lo; j < hi; ++j) {
            const float *offset = hidden.data() + owner[j] * 192;
            for (int k = 0; k < 192; ++k)
                x[j * 192 + k] += offset[k];
        }
    };
#ifdef ESP_PLATFORM
    worker->split(owner.size(), addVoice);
#else
    addVoice(0, owner.size());
#endif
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
    bool split = streaming && owner.size() >= 90 && owner.size() <= maxFrames;
#ifdef ESP_PLATFORM
    // Generate at most the first 30 frames and two frames of lookahead.
    // Leave the streaming memory threshold intact on smaller devices.
    if (split && kernel == Kernel::Mixed &&
        heap_caps_get_free_size(MALLOC_CAP_SPIRAM) >= 3584 * 1024) {
        spec.source.pitch = &spec.f0;
        spec.source.samples.resize(32 * 256);
        sourceJob = &spec.source;
    }
#endif
    // The prefix is held until complete. Project its final acoustic layer
    // once, keeping the same six-frame waveform and gain schedule.
    const bool held = tail && !tail->ids.empty();
    stack(x, "tacoustic_stack", 5, nullptr, split && !held ? &spec.pending : nullptr);
#ifdef ESP_PLATFORM
    sourceJob = nullptr;
#endif
    if (tail) tail->acousticReady = true;
    if (checkpoint(spec.pending.x.empty() ? "CHIBI:acoustic" : "CHIBI:acoustic_stream"))
        return false;
    if (!spec.pending.x.empty()) {
        spec.harmonic.reserve(owner.size() * 98);
        spec.noise.reserve(owner.size() * 36);
        return true;
    }
    spec.harmonic = linear(x, "tvocoder.harmonic");
    spec.noise = linear(x, "tvocoder.noise");
    return !cancelled;
}

#ifdef ESP_PLATFORM
// Interleave the next attention pass with waveform generation. Running
// both attention and the FFN between two audio callbacks risks underrun.
static bool extendSpectrum(Spectrum &s, int frames, int needed, AcousticPlan plan) {
    auto &tail = s.pending;
    const auto &at = tail.block;
    int start = s.harmonic.size() / 98;
    if (start == frames)
        return true;
    const int end = plan.end(start, frames);
    // The seven-tap depthwise filter reads three neighbours on either side.
    const int lo = max(0, start - 3), hi = min(frames, end + 3);
    if (hi > tail.attended) {
        auto first = tail.x.begin() + tail.attended * 192;
        Vec query(first, tail.x.begin() + hi * 192);
        attention(query, at + ".attention", true, nullptr, &query, nullptr, &tail.qkv, tail.attended);
        if (cancelled)
            return false;
        copy(query.begin(), query.end(), first);
        tail.attended = hi;
    }
    if (needed > start) {
        Vec x(tail.x.begin() + lo * 192, tail.x.begin() + hi * 192);
        unique_ptr<SpeechRows> prep(new SpeechRows);
        feedForward(x, at, *prep);
        norm(x, "tacoustic_stack.norm");
        auto append = [&](Vec &dst, const char *name, int width) {
            auto y = linear(x, name);
            if (!cancelled)
                dst.insert(dst.end(), y.begin() + (start - lo) * width, y.begin() + (end - lo) * width);
        };
        append(s.harmonic, "tvocoder.harmonic", 98);
        append(s.noise, "tvocoder.noise", 36);
        if (cancelled)
            return false;
    }
    return true;
}
#endif

constexpr float pi = 3.14159265358979323846f;
struct Complex {
    float re = 0, im = 0;
    Complex operator*(Complex b) const { return {re * b.re - im * b.im, re * b.im + im * b.re}; }
};
#ifdef ESP_PLATFORM
// ESP-IDF 5.5 newlib uses the same reduction and kernels for sinf and
// cosf. Share the reduction and keep both terms, including the low part.
extern "C" float __kernel_sinf(float, float, int);
extern "C" float __kernel_cosf(float, float);
extern "C" int __ieee754_rem_pio2f(float, float *);
extern "C" float __ieee754_expf(float);
extern "C" void chibi_fft(Complex *, int, const Complex *);

static inline Complex unitPhase(float a) {
    unsigned bits = bit_cast<unsigned>(a) & 0x7fffffff;
    if (bits <= 0x3f490fd8)
        return {__kernel_cosf(a, 0), __kernel_sinf(a, 0, 0)};
    if (bits >= 0x7f800000)
        return {cosf(a), sinf(a)};
    float r[2];
    int quadrant = __ieee754_rem_pio2f(a, r) & 3;
    float c = __kernel_cosf(r[0], r[1]), s = __kernel_sinf(r[0], r[1], 1);
    switch (quadrant) {
    case 1: return {-s, c};
    case 2: return {-c, -s};
    case 3: return {s, -c};
    default: return {c, s};
    }
}
#else
static inline Complex unitPhase(float a) { return {cosf(a), sinf(a)}; }
#endif

static void fft(Complex *x, Complex *roots, int n, bool fast, bool inverse = false) {
#ifdef ESP_PLATFORM
    if (fast) {
        // Private twiddles avoid modifying the FFT tables used by ASR.
        static_assert(sizeof(Complex) == 2 * sizeof(float));
        // For the inverse, filter() already conjugated the spectrum
        // and only reads the real part of the result.
        chibi_fft(x, n, roots);
        // The consumer gathers in bit-reversed order.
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
struct Band {
    Vec src, window;
    vector<Complex> fallback;
    float phase = 0;
    int step = 0;
    bool dirty = false;
    vector<uint16_t> order;
    float lifter[96];
    void extend(const Vec &f0, bool voiced, size_t limit) {
        size_t start = src.size() / 256;
        if (limit > start)
            src.resize(limit * 256);
        if (!voiced) {
            for (size_t i = start * 256; i < src.size(); i += 2) {
                float radius = sqrtf(-2.f * logf(1.f - uniform(i)));
                float angle = 2 * pi * uniform(i + 1);
                auto z = unitPhase(angle);
                src[i] = radius * z.re;
                src[i + 1] = radius * z.im;
            }
            return;
        }
        harmonics(f0, start, limit, nullptr);
    }

    struct Oscillator { float angle, frequency; };

    static inline float sample(float angle, float f) {
        float count = .47f * sampleRate / f, whole = float(int(count));
        float divisor = 2 * sinf(angle * .5f);
        float core = fabsf(divisor) < 1e-6f ? whole : sinf((whole + .5f) * angle) / divisor - .5f;
        return (core + (count - whole) * cosf((whole + 1) * angle)) * sqrtf(2.f / count);
    }

    static inline Oscillator oscillator(float a, float b, int j, float &phase) {
#ifdef ESP_PLATFORM
        float f = __ieee754_expf(a + (b - a) * (j / 256.f));
        // The interpolated frequency stays within the model's 50..1100 Hz
        // envelope. Recover the rounding error of the reciprocal product.
        constexpr float invRate = 1.f / sampleRate;
        float q = f * invRate;
        float error = f - q * sampleRate;
        phase += q + error * invRate;
        if (phase >= 1.f) phase -= 1.f;
#else
        float f = expf(a + (b - a) * (j / 256.f));
        phase += f / sampleRate;
        phase -= floorf(phase);
#endif
        float angle = 2 * pi * phase;
        return {angle, f};
    }

    void harmonics(const Vec &f0, size_t start, size_t limit, Oscillator *work) {
        for (size_t i = start; i < limit; ++i) {
            float a = logf(f0[i]), b = logf(f0[min(i + 1, f0.size() - 1)]);
            for (int j = 0; j < 256; ++j) {
                auto [angle, f] = oscillator(a, b, j, phase);
                if (work)
                    *work++ = {angle, f};
                else
                    src[i * 256 + j] = sample(angle, f);
            }
        }
    }

#ifdef ESP_PLATFORM
    static constexpr int fftSlots = 4 * (512 + 256);

    // Keep the phase recurrence serial. Both cores can evaluate the
    // independent band-limited samples once the angles are known.
    void excite(const Vec &f0, int limit) {
        constexpr int group = 8;
        // This job finishes before either band starts its FFT, so the
        // same space after the twiddles can be reused for the phase cache.
        if (!arena || arenaBytes < fftSlots * sizeof(Complex) + group * 256 * sizeof(Oscillator))
            return;
        auto work = reinterpret_cast<Oscillator *>(static_cast<Complex *>(arena) + fftSlots);
        int start = src.size() / 256;
        src.reserve(f0.size() * 256);
        if (limit > start)
            src.resize(limit * 256);
        while (start < limit) {
            const int end = min(start + group, limit);
            harmonics(f0, start, end, work);
            worker->split((end - start) * 256, [&](int lo, int hi) {
                auto out = src.data() + start * 256;
                for (int i = lo; i < hi; ++i)
                    out[i] = sample(work[i].angle, work[i].frequency);
            });
            start = end;
        }
    }
#endif

    // Overlap-add harmonic and noise sources with the neural cepstral envelopes.
#ifdef ESP_PLATFORM
    __attribute__((optimize("O3")))
#endif
    void filter(const Spectrum &s, Vec &audio, bool voiced, int ready) {
        const int n = voiced ? 512 : 256, hop = n / 4, steps = 256 / hop, frames = s.f0.size();
        const auto &coeff = voiced ? s.harmonic : s.noise;
        const int width = voiced ? 98 : 36;
        // Complete every window touching the requested prefix, including
        // its right context. Keep the overlapping tail for the following call.
        int end = ready == frames ? frames * steps + 3 : ready * steps + 2;
        if (!step)
            src.reserve(audio.size());
        extend(s.f0, voiced, min(frames, ready + 2));
        bool fast = false;
        Complex *roots = nullptr;
#ifdef ESP_PLATFORM
        if (arena && arenaBytes >= fftSlots * sizeof(Complex)) {
            roots = static_cast<Complex *>(arena) + (voiced ? 0 : 4 * 512);
            fast = true;
        }
#endif
        if (!fast) {
            fallback.resize(3 * n);
            roots = fallback.data();
        }
        auto frame = roots + n, cep = frame + n;
        auto spectrum = fast ? cep + n : frame;
        if (!step) {
            window.resize(n);
            order.resize(n);
            for (int i = 0, j = 0; i < n; ++i) {
                order[i] = fast ? j : i;
                int bit = n / 2;
                for (; j & bit; bit >>= 1)
                    j ^= bit;
                j ^= bit;
            }
            for (int j = 0; j < width - steps; ++j) {
                int k = j < 80 ? j : n - 1 - (j - 80);
                lifter[j] = !j ? 2.f : 4.f / (4 + min(k, n - k));
            }
        }
        if (!step || dirty) {
            dirty = false;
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
        }
        // Noise slices within one frame differ only in the real DC
        // coefficient. In the ESP-DSP radix-2 order this coefficient is
        // always in the unrotated half of every butterfly. The imaginary
        // outputs are identical. Reuse only their sine/cosine within this
        // filter call: the acoustic tail reuses arena between calls.
        Complex *phases = nullptr;
        int phaseFrame = -1;
#ifdef ESP_PLATFORM
        if (!voiced && fast && arenaBytes >= (fftSlots + 129) * sizeof(Complex))
            phases = static_cast<Complex *>(arena) + fftSlots;
#endif
        for (; step < end; ++step) {
            const int f = step;
            if (voiced && checkpoint())
                return;
            int offset = f * hop - n / 2;
            for (int j = 0; j < n; ++j) {
                int k = offset + j;
                frame[j] = {k >= 0 && k < int(src.size()) ? src[k] * window[j] : 0.f, 0};
            }
            int sub = min(f, frames * steps - 1);
            const bool reuse = phases && phaseFrame == sub / steps;
            phaseFrame = sub / steps;
            auto row = coeff.data() + sub / steps * width;
            auto next = coeff.data() + min((sub + 1) / steps, frames - 1) * width;
            fill(cep, cep + n, Complex{});
            for (int j = 0; j < width - steps; ++j) {
                int k = j < 80 ? j : n - 1 - (j - 80);
                cep[k].re = lifter[j] * (voiced ? .5f * (row[j] + next[j]) : row[j]);
            }
            cep[0].re += row[width - steps + sub % steps];
            fft(frame, roots, n, fast);
            fft(cep, roots, n, fast);
            for (int j = 0; j <= n / 2; ++j) {
                const int bin = order[j];
                float v = clamp(cep[bin].re, -14.f, 6.f);
#ifdef ESP_PLATFORM
                // The clamped argument cannot overflow or underflow.
                float mag = __ieee754_expf(v);
#else
                float mag = expf(v);
#endif
                auto phase = reuse ? phases[j] : unitPhase(cep[bin].im);
                if (phases && !reuse)
                    phases[j] = phase;
                auto z = frame[bin] * Complex{mag * phase.re, mag * phase.im};
                if (fast)
                    z.im = -z.im;
                spectrum[j] = z;
                if (j && j < n / 2)
                    spectrum[n - j] = {z.re, -z.im};
            }
            fft(spectrum, roots, n, fast, true);
            for (int j = 0; j < n; ++j) {
                int k = offset + j;
                if (k < 0 || k >= int(audio.size()))
                    continue;
                float value = spectrum[order[j]].re * window[j];
                float weight = 1.5f;
                if (k < hop) {
                    weight -= window[k + 3 * hop] * window[k + 3 * hop];
                    audio[k] += value / (n * weight);
                } else {
#ifdef ESP_PLATFORM
                    // Divisors are 384 and 768. Compensate the rounded
                    // reciprocal before the separate overlap-add rounding.
                    float inv = voiced ? 1.f / 768.f : 1.f / 384.f;
                    float divisor = voiced ? 768.f : 384.f;
                    float q = value * inv;
                    float err = value - q * divisor;
                    audio[k] += q + err * inv;
#else
                    audio[k] += value / (n * weight);
#endif
                }
            }
        }
    }
};
#ifdef ESP_PLATFORM
// Use otherwise idle cycles before waiting on GDMA. Only retain complete
// frames and a matching phase; resume partial work via the normal path.
void SourceJob::advance(int budget) {
    const int limit = min(int(samples.size()), count + budget);
    if (count >= limit)
        return;
    for (; count < limit; ++count) {
        int j = count % 256;
        if (!j) {
            a = logf((*pitch)[count / 256]);
            b = logf((*pitch)[count / 256 + 1]);
        }
        const auto [angle, f] = Band::oscillator(a, b, j, phase);
        samples[count] = Band::sample(angle, f);
        if (j == 255) completePhase = phase;
    }
}
#endif
bool synthesize(const char *text, int16_t *pcm, size_t &samples, Progress progress, const char *caption,
                float speed, Stream stream, void *context, SentenceTail *tail) {
    notify = progress;

    cancelled = false;
    samples = 0;
#ifdef ESP_PLATFORM
    notifyAt = 0;
    beforePlayback = true;
    Scratch scratch;
    string pool = string("CHIBI_SRAM:") + to_string(arenaBytes) + "\nCHIBI_MATH:" + kernelName();
    checkpoint(pool.c_str());
    // Retry if the boot-time allocation failed.
    preparePhases();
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
    const bool continuation = tail && !tail->ids.empty();
    if (continuation) {
        if (tail->ids.size() != tail->pitch.size()) return false;
        input = std::move(*tail);
        *tail = {};
    } else {
        size_t cut = 0;
        if (!readText(text, input, caption, tail ? &cut : nullptr))
            return false;
        if (cut && cut + 1 < input.ids.size()) {
            // Keep the pause on the first segment and frame each side with
            // the ordinary start/end tokens. No change to the predicted pitch.
            tail->push(1);
            for (size_t i = cut; i < input.ids.size(); ++i)
                tail->push(input.ids[i], input.pitch[i]);
            input.ids.resize(cut);
            input.pitch.resize(cut);
            input.push(2);
        }
    }
    Band harmonic, hiss;
    Spectrum spec;
    if (!predict(input, spec, speed, stream != nullptr, tail))
        return false;
#ifdef ESP_PLATFORM
    harmonic.src = std::move(spec.source.samples);
    harmonic.src.resize(spec.source.count / 256 * 256);
    harmonic.phase = spec.source.completePhase;
    beforePlayback = false;
#endif
    Vec audio(spec.f0.size() * 256, 0.f);
#ifdef ESP_PLATFORM
    Vec noise(audio.size(), 0.f);
#endif
    float peak = 0, gain = 30000.f / peakFloor;
    const int frames = spec.f0.size();
#ifdef ESP_PLATFORM
    const auto plan = acousticPlan(frames, continuation);
#endif
    const int chunk = stream ? 6 : max(1, frames);
    size_t combined = 0, emitted = 0;
    auto rise = [](float t) { return .5f - .5f * cosf(pi * clamp(t - 1, 0.f, 1.f)); };
    for (int f = 0; f < frames; f += chunk) {
        const int ready = min(frames, f + chunk);
        const bool last = ready == frames;
#ifdef ESP_PLATFORM
        const int needed = min(frames, ready + 2);
        const int available = spec.harmonic.size() / 98;
        if (!spec.pending.x.empty() && plan.due(available, needed, frames)) {
            if (!extendSpectrum(spec, frames, needed, plan))
                return false;
            // Projection tiles reuse the FFT scratch, including its twiddles.
            harmonic.dirty = hiss.dirty = true;
        }
        harmonic.excite(spec.f0, needed);
        worker->split(2, [&](int lo, int hi) {
            if (!lo)
                harmonic.filter(spec, audio, true, ready);
            if (hi == 2)
                hiss.filter(spec, noise, false, ready);
        });
#else
        harmonic.filter(spec, audio, true, ready);
        if (!cancelled)
            hiss.filter(spec, audio, false, ready);
#endif
        if (cancelled)
            return false;
        const size_t valid = ready * 256;
        for (size_t i = combined; i < valid; ++i) {
            float &v = audio[i];
#ifdef ESP_PLATFORM
            v += noise[i];
#endif
            if (!isfinite(v))
                return false;
            if (i < 128u * spec.lead || audio.size() - i < 128u * spec.trail)
                v *= rise(i / (64.f * spec.lead)) * rise((audio.size() - i) / (64.f * spec.trail));
            peak = max(peak, fabsf(v));
        }
        // Hold back 21 ms already covered by the previous peak calculation.
        // A later louder syllable can lower the gain smoothly before it starts.
        constexpr size_t lookahead = 512;
        size_t until = last ? valid : valid - lookahead;
        float target = 30000.f / max(peakFloor, peak);
        for (size_t i = emitted; i < until; ++i) {
            float level = target;
            if (i < combined && target < gain)
                level += (gain - target) * (float(combined - i) / lookahead);
            pcm[i] = lrintf(audio[i] * level);
        }
        combined = valid;
        emitted = until;
        gain = target;
        if (last && peak < .001f)
            return false;
        if (stream && !stream(context, emitted, audio.size()))
            return false;
    }
    if (!frames)
        return false;
#ifdef ESP_PLATFORM
    if (checkpoint(("CHIBI_STACK:" + to_string(uxTaskGetStackHighWaterMark(nullptr))).c_str()))
        return false;
#endif
    samples = audio.size();
    return true;
}
#endif // K151_DISTILLED
} // namespace chibi
