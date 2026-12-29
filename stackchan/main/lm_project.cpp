#include "lm_project.h"
#include "row_transfer.hpp"
#include <algorithm>
#include <cstdint>
#include <memory>

extern "C" void chibi_dot8_tile(const int8_t *, const int8_t *, int, int, int32_t *);

// CPU writes finish before the immutable model is opened. Publish each
// matrix once, rather than writing back megabytes on every token batch.
extern "C" int klm_prepare_s3(const int8_t *weights, size_t bytes) {
    return !(uintptr_t(weights) & 63) && !(bytes & 63) && esp_ptr_external_ram(weights) &&
           esp_cache_msync(const_cast<int8_t *>(weights), bytes, ESP_CACHE_MSYNC_FLAG_DIR_C2M) == ESP_OK;
}

// Stage the next group of output rows while consuming the current group.
// On failure the caller overwrites the complete projection via its original row-wise path.
extern "C" int klm_project_s3(const int8_t *weights, const float *scales, int rows, int cols,
                              const int8_t *inputs, int stride, const float *factors, int count, float *out) {
    constexpr int bankBytes = 24 * 1024;
    constexpr int chunk = 3072;
    static_assert(bankBytes / chunk <= chibi::transferRows);
    auto &dma = chibi::transfers;
    if ((cols != 256 && cols != KLM_FF) || !dma.open())
        return 0;
    std::unique_ptr<int8_t, decltype(&free)> memory(static_cast<int8_t *>(heap_caps_aligned_alloc(
        64, 2 * bankBytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT)), &free);
    if (!memory)
        return 0;
    const int batch = bankBytes / cols;
    auto fetch = [&](int bank, int first) {
        if (first >= rows) return;
        const int bytes = std::min(rows - first, batch) * cols;
        for (int k = 0; k < bytes; k += chunk)
            dma.add(weights + first * cols + k, memory.get() + bank * bankBytes + k,
                    std::min(bytes - k, chunk));
        dma.start();
    };
    alignas(16) int32_t dots[bankBytes / 256];
    fetch(0, 0);
    for (int first = 0, bank = 0; first < rows; first += batch, bank ^= 1) {
        dma.wait();
        if (!dma.ok()) return 0;
        fetch(bank ^ 1, first + batch);
        const int size = std::min(rows - first, batch);
        for (int i = 0; i < count; ++i) {
            chibi_dot8_tile(inputs + i * stride, memory.get() + bank * bankBytes, cols, size, dots);
#pragma GCC unroll 4
            for (int j = 0; j < size; ++j)
                out[i * rows + first + j] = float(dots[j]) * factors[i] * scales[first + j];
        }
    }
    return 1;
}
