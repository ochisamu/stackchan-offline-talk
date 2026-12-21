#include "../../ralomi/mora_beam.hpp"
#include <array>
#include <cassert>

int main() {
    assert(!hasSpokenMora("") && !hasSpokenMora("ー") && !hasSpokenMora("ーー"));
    assert(hasSpokenMora("え") && hasSpokenMora("おー"));
    MoraBeam beam;
    beam.reset();
    using Row = std::array<int16_t, 5>;
    auto feed = [&](const Row &row) { beam.step(row.data(), row.size(), 1.f); };
    const Row a{-30, -30, 0, -30, -30}, blank{0, -30, -30, -30, -30};
    feed(a);
    feed(a);
    assert(beam.best() == std::string(1, char(2)));
    feed(blank);
    feed(a);
    assert(beam.best() == std::string(2, char(2)));
    beam.reset();
    assert(beam.best().empty());
    // Blank is the largest individual score twice. The paths that emit A
    // on either step (or on both) collectively outweigh the all-blank path.
    const Row ambiguous{1, -30, 0, -30, -30};
    feed(ambiguous);
    feed(ambiguous);
    assert(beam.best() == std::string(1, char(2)));
    beam.reset();
    std::array<int16_t, 157> large;
    large.fill(-50);
    large.back() = 0;
    beam.step(large.data(), large.size(), 1.f);
    assert(static_cast<unsigned char>(beam.best()[0]) == 156);
    // Every history indexes a sorted, non-overlapping range in flash.
    using namespace mora_prior;
    assert(contexts[0].start == 0);
    for (int i = 0; i < size; ++i) {
        int end = i + 1 < size ? offsets[i + 1] : histories;
        for (int j = 0; j < size; ++j)
            assert(offsets[i] + slots[i * size + j] < end);
    }
    for (int i = 0; i < histories; ++i) {
        assert(contexts[i].bigram && contexts[i].backoff);
        assert(contexts[i].start <= contexts[i+1].start);
        assert(contexts[i+1].start <= sizeof(edges) / sizeof(Edge));
        int last = 1;
        for (int j = contexts[i].start; j < contexts[i+1].start; ++j) {
            assert(edges[j].token > last && edges[j].token < size);
            assert(edges[j].multiplier);
            last = edges[j].token;
        }
    }

    // After ko-n, a near tie favors da over ni, but acoustic evidence wins
    // when ni is clear. Neither a held syllable nor reset may retain a bonus.
    constexpr int ko = 11, n = 72, da = 32, ni = 38;
    auto emit = [&](int id, int other = 0, int score = -100) {
        large.fill(-100);
        large[id] = 0;
        large[other] = score;
        beam.step(large.data(), large.size(), 1.f);
    };
    assert(bonus(ko, n, da) > bonus(ko, n, ni));
    for (int alternative : {-1, -10}) {
        beam.reset();
        emit(ko);
        emit(ko);
        emit(n);
        emit(ni, da, alternative);
        assert(beam.best().size() == 3);
        assert(beam.best().back() == (alternative == -1 ? da : ni));
    }

    // Check every key and every gap in the compressed conversation rows.
    for (int a = 0; a < size; ++a) {
        int pos = chatOffsets[a];
        for (int b = 0; b < size; ++b) {
            for (int c = 0; c < size; ++c) {
                bool hit = pos < chatOffsets[a + 1] && chatKeys[pos] == (b << 8 | c);
                assert(conversational(a, b, c) == hit);
                if (hit) ++pos;
            }
        }
        assert(pos == chatOffsets[a + 1]);
    }

    // Test a single emission against blank. The exact threshold depends on
    // the profile. A default reset after a short turn must restore baseline.
    int differences = 0;
    for (int id = 2; id < size; ++id) {
        large.fill(-100);
        large[0] = 5;
        large[id] = 0;
        bool accepted = false;
        for (bool chat : {true, false}) {
            if (chat) beam.reset(true);
            else beam.reset();
            beam.step(large.data(), large.size(), .2f);
            float weight = bonus(0, 0, id) * (chat && conversational(0, 0, id) ? 1.5f : 1.f);
            assert(beam.best().empty() == (weight < std::exp(1.f / (chat ? 1.2f : 1.6f))));
            if (chat) accepted = !beam.best().empty();
            else differences += accepted != !beam.best().empty();
        }
    }
    assert(differences > 0);
}
