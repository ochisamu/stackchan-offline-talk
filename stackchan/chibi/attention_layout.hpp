#pragma once

namespace chibi {
// Two rows A,B of padded width w. Pack each group of four as
// A0 A1 B0 B1 in the first half and A2 A3 B2 B3 in the second.
// The corresponding element of B is two floats past this offset.
constexpr int pairedOffset(int j, int w) {
    return (j & 2 ? w : 0) + (j & ~3) + (j & 1);
}
} // namespace chibi
