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
    // Encoder inputs can already hide the next weight decode at 24 rows.
    // For shorter sequences, split the decode itself across both cores.
    const bool overlap = !pipeline && resident && n >= 24 && available >= 32 && rows >= std::min(128, available);
    const int banks = overlap ? 2 : 1;
    int cols = std::min(128, available / banks);
    int batch = 0;
    if (pipeline) {
        // [weights][resident inputs][two dot banks][two staged input banks].
        // Only one of the two input layouts is present. Leave room for
        // eight rows per bank where possible, keeping columns in groups of 16.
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
            while (cols > 48 && capacityForBatch() < 8)
                cols -= 16;
        }
        batch = capacityForBatch();
    }
    return {resident, overlap, banks, cols, batch};
}
} // namespace chibi
