// Host-side checks for the exact arithmetic used by the K151 vocoder.
#include "../chibi/chibi.hpp"
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

static float corrected(float x, float divisor) {
    const float inv = 1.f / divisor;
    const float q = x * inv;
    return std::fma(std::fma(-q, divisor, x), inv, q);
}

// A real change at index zero must leave the imaginary bins unchanged.
// Model the unrotated left operand and the AES3 multiply/FMA order.
struct Pair { float re, im; };
static void transform(Pair *z, int n) {
    for (int span = n / 2; span; span >>= 1) {
        for (int base = 0; base < n; base += 2 * span) {
            float a = float(base) / n, c = std::cos(a), s = std::sin(a);
            for (int i = base; i < base + span; ++i) {
                auto x = z[i], y = z[i + span];
                float u = std::fma(s, y.im, c * y.re);
                float v = std::fma(-s, y.re, c * y.im);
                z[i] = {x.re + u, x.im + v};
                z[i + span] = {x.re - u, x.im - v};
            }
        }
    }
}

int main() {
    // Scaling by powers of two commutes with these operations in the
    // normal range. Cover every significand of both polarities.
    for (float d : {float(chibi::sampleRate), 384.f, 768.f})
        for (uint32_t i = 0; i < (1u << 23); ++i) {
            float x = std::bit_cast<float>(0x43800000u | i);
            assert(corrected(x, d) == x / d);
            assert(corrected(-x, d) == -x / d);
        }
    for (int run = 1; run <= 128; ++run) {
        Pair x[256]{}, y[256]{};
        for (int i = 1; i < 32; ++i)
            x[i].re = y[i].re = std::sin(float(i * run));
        x[0].re = -run / 10.f;
        y[0].re = run / 7.f;
        transform(x, 256);
        transform(y, 256);
        for (int i = 0; i < 256; ++i)
            assert(std::bit_cast<uint32_t>(x[i].im) == std::bit_cast<uint32_t>(y[i].im));
    }
    std::puts("Vocoder: 3 divisors, both signs, all significands and 128 noise frames OK");
}
