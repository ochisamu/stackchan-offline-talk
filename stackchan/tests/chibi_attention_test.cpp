// Model the two consecutive passes in chibi_dot2x2. Target PCM checks
// additionally exercise the S3 load and store instructions themselves.
#include "../chibi/attention_layout.hpp"
#include "../chibi/chibi.hpp"
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

using namespace chibi;

static float reduce(const float *x) {
    return ((x[0] + x[1]) + x[2]) + x[3];
}

static float reference(const float *a, const float *b, int width) {
    float sums[4];
    for (int j = 0; j < 4; ++j)
        sums[j] = a[j] * b[j];
    for (int j = 4; j < width; ++j)
        sums[j % 4] = std::fma(a[j], b[j], sums[j % 4]);
    return reduce(sums);
}

static void checkProjection() {
    // One pass loads K and V together, the next overwrites them with Q.
    bool seen[3 * headWidth]{};
    for (int head = 0; head < headWidth; head += headChannels) {
        for (int first : {1, 0}) {
            int count = first ? 2 : 1;
            for (int r = 0; r < count * headChannels; ++r) {
                int id = projectionRow(head, first, r);
                assert(id >= 0 && id < 3 * headWidth && !seen[id]);
                assert(id / headWidth == first + r / headChannels);
                assert(id % headWidth == head + r % headChannels);
                seen[id] = true;
            }
        }
    }
    for (bool hit : seen) assert(hit);
    for (int m = 1; m <= maxFrames; ++m) {
        int kv = 2 * ((m + 3) & ~3) * headChannels * sizeof(float);
        assert(spareHeadRows(m, kv - 1) < 0);
        assert(spareHeadRows(m, kv) == 0);
        assert(spareHeadRows(m, kv + headWeightBytes - 1) < headWeightRows);
        assert(spareHeadRows(m, kv + headWeightBytes) == headWeightRows);
    }
}

int main() {
    checkProjection();
    std::mt19937 rng(275);
    int checks = 0;
    for (int m = 1; m <= maxFrames; ++m) {
        int width = (m + 3) & ~3;
        float rows[4][maxFrames]{}, packed[2][2 * maxFrames];
        bool used[2 * maxFrames]{};
        for (int j = 0; j < width; ++j) {
            int pos = pairedOffset(j, width);
            assert(pos >= 0 && pos + 2 < 2 * width);
            assert(!used[pos] && !used[pos + 2]);
            used[pos] = used[pos + 2] = true;
            for (int r = 0; r < 4; ++r) {
                if (j < m)
                    rows[r][j] = (int(rng() >> 8) - 8388608) / 4194304.f;
                packed[r / 2][pos + (r % 2) * 2] = rows[r][j];
            }
        }
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c) {
                float sums[4];
                for (int pass = 0; pass < 2; ++pass)
                    for (int j = 0; j < width; j += 4)
                        for (int t = 0; t < 2; ++t) {
                            int at = pass * width + j + t;
                            float a = packed[0][at + 2 * r], b = packed[1][at + 2 * c];
                            float &v = sums[2 * pass + t];
                            v = j ? std::fma(a, b, v) : a * b;
                        }
                auto actual = std::bit_cast<uint32_t>(reduce(sums));
                auto expected = std::bit_cast<uint32_t>(reference(rows[r], rows[c + 2], width));
                assert(actual == expected);
                ++checks;
            }
    }
    std::printf("Paired attention: %d dot products bit exact\n", checks);
}
