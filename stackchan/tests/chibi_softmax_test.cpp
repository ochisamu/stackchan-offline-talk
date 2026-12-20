// Host arithmetic check for chibi_softmax in stackchan/chibi/dot16.S.
// The fractional part covers all 2^23 cases. Away from underflow, changing
// the input exponent shifts the result by the same power of two.
#include <bit>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <initializer_list>

// Reference implementation from 77c6899.
static float oldTerm(float t) {
    const uint32_t bits = std::bit_cast<uint32_t>(t);
    if (((bits >> 23) & 255u) < 16)
        return 0.f;
    uint32_t m = (bits & 0x7fffffu) | 0x800000u;
    const unsigned shift = m < (315u << 15);
    const uint64_t product = uint64_t(m << shift) * 0xd00d00d0u;
    const uint32_t rounded = (product >> 32) + ((product >> 31) & 1u);
    return std::bit_cast<float>((((bits >> 23) - 13u - shift) << 23) + rounded);
}

// The ESP32-S3 madd.s instructions round only after accumulation.
// Multiplication by a rounded reciprocal alone does not match division.
static float term(float t) {
    constexpr float inv = 1.f / 5040.f;
    const float q = t * inv;
    const float residual = std::fma(q, -5040.f, t);
    return std::fma(residual, inv, q);
}

int main() {
    for (uint32_t i = 0; i < (1u << 23); ++i) {
        const float t = std::bit_cast<float>(0xbf000000u + i);
        assert(term(t) == oldTerm(t));
        assert(term(-t) == oldTerm(-t));
        assert(term(t) == t / 5040.f);
        assert(term(-t) == -t / 5040.f);
    }
    for (uint32_t e = 0; e <= 126; ++e) {
        for (uint32_t mantissa : {0u, 1u, (315u << 15) - 0x800001u,
                                   (315u << 15) - 0x800000u, 0x7fffffu}) {
            const float t = std::bit_cast<float>((e << 23) | mantissa);
            assert(1.f / 720 + term(t) == 1.f / 720 + oldTerm(t));
            assert(1.f / 720 + term(-t) == 1.f / 720 + oldTerm(-t));
        }
    }
    std::puts("seventh term: all 8388608 significands, both signs, exponent edges OK");
}
