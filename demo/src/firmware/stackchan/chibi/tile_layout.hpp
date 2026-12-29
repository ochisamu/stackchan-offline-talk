#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace chibi {
// One descriptor per row, per direction. Activation streaming drains
// and refills the other bank in a single transaction.
constexpr int transferRows = 24;
template<class T> constexpr int activationRows(std::size_t bytes) {
    return std::min(transferRows / 2, int(bytes / (2 * 640 * (sizeof(float) + sizeof(T)))));
}
constexpr int scatterRows(int batch) { return 2 * batch / 3; }

// At startup both cores are free. Subsequently CPU1 scales the prior
// batch and submits it to GDMA. Only the slower S16 products leave
// enough time for it to help with more rows. A single worker gets [0,2).
struct ScatterRange { int first, last; };
template<class T> constexpr ScatterRange scatterRange(int length, int step, bool resident, int lo, int hi) {
    // For staged inputs CPU1 must refill the other bank. Keep the
    // original single-core dot loop in that case, even during priming.
    if (!resident) return {0, lo ? 0 : length};
    const int extra = sizeof(T) == 2 ? 2 * length / 5 : 0;
    const int cut = step == 0 ? length / 2 : length - extra;
    return {lo ? cut : 0, hi == 2 ? length : cut};
}

// The mixed acoustic projection can keep all weights and both input
// banks in SRAM. One deferred dot row per bank, plus a local dot row.
struct alignas(16) Project640Scratch {
    static constexpr int width = 640, cols = 192, batch = 3;
    std::int8_t rows[width * cols];
    float in[2 * batch * width];
    std::int8_t acts[2 * batch * width];
    float scales[cols];
    std::int32_t pending[2 * cols], dots[cols];

    static constexpr bool defer(int next, int row, int n) {
        return row == 0 && next < n;
    }
};
static_assert(sizeof(Project640Scratch) <= 144 * 1024);
static_assert(offsetof(Project640Scratch, in) % 16 == 0 && offsetof(Project640Scratch, acts) % 16 == 0);
static_assert(Project640Scratch::batch <= transferRows);

constexpr int ringFloats = 8 * 192;
struct TileLayout {
    bool resident, overlap;
    int banks, cols, batch;
};

// Plan a projection in the contiguous SRAM available for this utterance.
// The same calculation is exercised on the host for every supported pool.
template <class T>
inline TileLayout tileLayout(std::size_t arenaBytes, int n, int width, int rows, bool prep) {
    int capacity = int(arenaBytes / sizeof(T));
    bool resident = (n + std::min(rows, 16)) * width <= capacity;
    // Reuse the weight area for two normalization rings until decode starts.
    // The pipeline may give up 16 columns to its dot buffers below.
    if (prep && (capacity - (n + 16) * width) * int(sizeof(T)) < 2 * ringFloats * int(sizeof(float)))
        resident = false;
    const int available = (capacity - (resident ? n * width : 0)) / width;
    // With many frames CPU1 applies scales and residuals while CPU0
    // computes the next batch. Small tiles instead overlap weight decoding.
    const bool pipeline = n >= 64 && width >= 192 && available >= 64 && rows >= 128;
    // Even short inputs can overlap the next weight decode when
    // the dot-product core helps finish that decode after its own work.
    const bool overlap = !pipeline && resident && n >= 4 && available >= 32 && rows >= std::min(128, available);
    const int banks = overlap ? 2 : 1;
    int cols = std::min(128, available / banks);
    // For S16 at 271 frames, a 96-column tile can leave only eight
    // rows per bank. Prefer complete 64-column tiles with room for GDMA.
    if (pipeline && sizeof(T) == 2 && width == 192 && resident && available < 144 &&
        (rows == 576 || rows == 640))
        cols = 64;
    int batch = 0;
    if (pipeline) {
        // [weights][resident inputs][two dot banks][two staged input banks].
        // Only one of the two input layouts is present. Leave room for
        // eight rows per bank where possible. Six suffice for 640-wide
        // projections and can avoid an extra pass over the input.
        const int rowBytes = width * sizeof(T);
        auto capacityForBatch = [&]() {
            const int bytes = (available - cols) * rowBytes;
            const int perRow = cols * sizeof(std::int32_t) + (resident ? 0 : rowBytes);
            return std::min(24, bytes / (2 * perRow));
        };
        if (resident) {
            // The two rings below the resident input need all but the
            // 16 columns reserved above. Never trim a second group.
            if (capacityForBatch() < 8)
                cols -= 16;
        } else {
            cols &= ~15;
            while (cols > 48 && capacityForBatch() < (width == 640 ? 6 : 8))
                cols -= 16;
        }
        batch = capacityForBatch();
    }
    return {resident, overlap, banks, cols, batch};
}
} // namespace chibi
