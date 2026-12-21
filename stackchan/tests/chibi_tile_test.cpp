// Exercise both resident and double-buffered layouts without ESP-IDF.
#include "../chibi/chibi.hpp"
#include "../chibi/tile_layout.hpp"
#include <cassert>
#include <cstdio>

template <class T> int check() {
    int cases = 0;
    // Cover partial batches, the empty drain, and the sequential fallback.
    for (int length = 0; length <= chibi::scatterRows(24); ++length) {
        for (int step : {0, 1, 2, 3}) {
            auto a = chibi::scatterRange<T>(length, step, true, 0, 1);
            auto b = chibi::scatterRange<T>(length, step, true, 1, 2);
            auto solo = chibi::scatterRange<T>(length, step, true, 0, 2);
            assert(a.first == 0 && a.last >= 0 && a.last <= length);
            assert(a.last == b.first && b.last == length);
            assert(solo.first == 0 && solo.last == length);
            auto staged = chibi::scatterRange<T>(length, step, false, 0, 1);
            auto helper = chibi::scatterRange<T>(length, step, false, 1, 2);
            assert(staged.first == 0 && staged.last == length);
            assert(helper.first == helper.last);
            if (!step) assert(a.last == length / 2);
            if (step && sizeof(T) == 1) assert(b.first == b.last);
        }
    }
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

// Tag each activation and deferred dot with its original frame number.
// Include the drain iteration, where the final batch may be partial.
void checkProject640() {
    using Work = chibi::Project640Scratch;
    constexpr int batch = Work::batch;
    static_assert(sizeof(Work) == 145152);
    static_assert(Work::width * sizeof(float) < 4096 && Work::width * sizeof(float) % 64 == 0);
    for (int n = 64; n <= chibi::maxFrames; ++n) {
        int tags[2 * batch]{}, pending[2] = {-1, -1};
        int writes[chibi::maxFrames]{};
        for (int j = 0, bank = 0; j < n + batch; j += batch, bank ^= 1) {
            const int prev = bank ^ 1;
            if (j) {
                assert(pending[prev] == -1);
                for (int r = 0; r < batch && j - batch + r < n; ++r) {
                    int frame = tags[prev * batch + r];
                    assert(frame == j - batch + r);
                    if (Work::defer(j, r, n)) {
                        assert(pending[prev] == -1);
                        pending[prev] = frame;
                    } else {
                        ++writes[frame];
                    }
                }
            }
            if (j >= 2 * batch) {
                assert(pending[bank] == j - 2 * batch && tags[bank * batch] == pending[bank]);
                ++writes[pending[bank]];
                pending[bank] = -1;
            }
            for (int r = 0; r < batch && j + r < n; ++r)
                tags[bank * batch + r] = j + r;
        }
        assert(pending[0] == -1 && pending[1] == -1);
        for (int j = 0; j < n; ++j)
            assert(writes[j] == 1);
    }
}

int main() {
    checkProject640();
    constexpr int bytes = 144 * 1024;
    // The short text encoder can decode ahead from the fourth input row.
    assert(!chibi::tileLayout<int16_t>(bytes, 3, 256, 768, false).overlap);
    assert(chibi::tileLayout<int16_t>(bytes, 4, 256, 768, false).overlap);
    // K151 conversation trace. Preserve space for the DMA writer and
    // keep the 640-to-192 projection to two passes over its staged input.
    for (int rows : {576, 640}) {
        auto plan = chibi::tileLayout<int16_t>(bytes, 271, 192, rows, true);
        assert(plan.resident && plan.cols == 64 && plan.batch >= 12);
    }
    auto project = chibi::tileLayout<int16_t>(bytes, 271, 640, 192, false);
    assert(!project.resident && project.cols == 96 && project.batch >= 6);

    std::printf("SRAM layouts checked: %d\n", check<int8_t>() + check<int16_t>());
}
