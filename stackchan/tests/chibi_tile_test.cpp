// Exercise both resident and double-buffered layouts without ESP-IDF.
#include "../chibi/chibi.hpp"
#include "../chibi/tile_layout.hpp"
#include <cassert>
#include <cstdio>

template <class T> int check() {
    int cases = 0;
    for (int kb : {24, 32, 48, 56, 64, 72, 80, 96, 104, 112, 128, 144}) {
        const int bytes = kb * 1024;
        const int chunk = chibi::activationRows<T>(bytes);
        assert(2 * chunk <= chibi::transferRows);
        assert(2 * chunk * 640 * (sizeof(T) + sizeof(float)) <= size_t(bytes));
        for (int n = 1; n <= chibi::maxFrames; ++n)
            for (int width = 32; width <= 1024; width += 32)
                for (int rows : {1, 36, 98, 128, 192, 576, 640, 1024})
                    for (bool prep : {false, true}) {
                        if (prep && (width != 192 || (rows != 576 && rows != 640)))
                            continue;
                        const auto [resident, overlap, banks, cols, batch] =
                            chibi::tileLayout<T>(bytes, n, width, rows, prep);
                        assert(cols > 0 && cols <= 128 && batch >= 0 && batch <= 24);
                        assert(banks == 1 + int(overlap) && (!overlap || (resident && !batch)));
                        const int row = width * sizeof(T);
                        int used = banks * cols * row;
                        if (prep)
                            assert(2 * chibi::ringFloats * int(sizeof(float)) <= (resident ? used : bytes));
                        if (resident)
                            used += n * row;
                        assert(used % 16 == 0);
                        if (batch >= 4) {
                            used += 2 * batch * cols * sizeof(int32_t);
                            if (!resident) {
                                assert(used % 16 == 0);
                                used += 2 * batch * row;
                            }
                        }
                        if (batch >= 12 && width == 192 && (rows == 576 || rows == 640) &&
                            cols % 16 == 0 && n >= 96) {
                            const int chunk = chibi::scatterRows(batch);
                            assert(chunk > 0 && chunk <= chibi::transferRows);
                            assert(3 * chunk <= 2 * batch);
                            for (int i = 0; i < rows; i += cols) {
                                const int count = std::min(cols, rows - i);
                                assert(count * sizeof(float) % 64 == 0);
                            }
                        }
                        assert(used <= bytes);
                        ++cases;
                    }
    }
    return cases;
}

int main() {
    std::printf("SRAM layouts checked: %d\n", check<int8_t>() + check<int16_t>());
}
