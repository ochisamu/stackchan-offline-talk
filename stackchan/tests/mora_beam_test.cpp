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
}
