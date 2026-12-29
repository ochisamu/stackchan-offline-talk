#pragma once

namespace chibi {
// Two rows A,B of padded width w. Pack each group of four as
// A0 A1 B0 B1 in the first half and A2 A3 B2 B3 in the second.
// The corresponding element of B is two floats past this offset.
constexpr int pairedOffset(int j, int w) {
    return (j & 2 ? w : 0) + (j & ~3) + (j & 1);
}

// The QKV tensor has three consecutive groups of four 48-channel heads.
// Reuse the same 96-row INT8 bank for K+V first, then Q.
constexpr int headChannels = 48;
constexpr int headWidth = 4 * headChannels;
constexpr int headWeightRows = 2 * headChannels;
constexpr int headWeightBytes = headWeightRows * headWidth;
constexpr int projectionRow(int head, int block, int row) {
    return head + (block + row / headChannels) * headWidth + row % headChannels;
}
// Each padded K, V or phase row occupies 48 floats, the same space
// as one row of 192 signed bytes in the projection bank.
static_assert(headWidth == headChannels * sizeof(float));
constexpr int spareHeadRows(int frames, int bytes) {
    return bytes / headWidth - 2 * ((frames + 3) & ~3);
}
} // namespace chibi
