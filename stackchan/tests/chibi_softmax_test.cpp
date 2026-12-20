// Host arithmetic check for chibi_softmax in stackchan/chibi/dot16.S.
// The fractional part covers all 2^23 cases. Away from underflow, changing
// the input exponent shifts the result by the same power of two.
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>

static float term(float t) {
    const uint32_t bits = std::bit_cast<uint32_t>(t);
    if (((bits >> 23) & 255u) < 16)
        return 0.f;
    uint32_t m = (bits & 0x7fffffu) | 0x800000u;
    const unsigned shift = m < (315u << 15);
    const uint64_t product = uint64_t(m << shift) * 0xd00d00d0u;
    const uint32_t rounded = (product >> 32) + ((product >> 31) & 1u);
    return std::bit_cast<float>((((bits >> 23) - 13u - shift) << 23) + rounded);
}

int main() {
    for (uint32_t i = 0; i < (1u << 23); ++i) {
        const float t = std::bit_cast<float>(0xbf000000u + i);
        assert(term(t) == t / 5040.f);
        assert(term(-t) == -t / 5040.f);
    }
    for (uint32_t e = 0; e <= 126; ++e) {
        const float t = std::bit_cast<float>((e << 23) | 0x7fffffu);
        assert(1.f / 720 + term(t) == 1.f / 720 + t / 5040.f);
        assert(1.f / 720 + term(-t) == 1.f / 720 - t / 5040.f);
    }
    std::puts("seventh term: all 8388608 significands, both signs, exponent edges OK");
}
