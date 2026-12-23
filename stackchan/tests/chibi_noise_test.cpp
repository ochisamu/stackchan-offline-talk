// Host check for the flash-table boundary in the K151 vocoder.
// Compile with -std=c++17 -O3 -DK151_LEXIBIT -DCHIBI_MAPPED.
#include "../chibi/student/synth.cpp"
#include <cassert>
#include <vector>

int main() {
    using namespace chibi;
    constexpr int cached = noiseFrames * Hop, total = MaxFrames * Hop;
    static_assert(total > cached);
    synthInit();
    std::vector<float> reference(total), resumed(total);
    white(total, reference.data());
    white(cached, resumed.data());
    white(total - cached, resumed.data() + cached, cached);
    assert(reference == resumed);
}
