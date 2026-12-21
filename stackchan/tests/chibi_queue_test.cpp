#include "../main/playback_queue.hpp"
#include "../chibi/acoustic_plan.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using namespace chibi_queue;
    int16_t silent[3200] = {};
    assert(silentPrefix(silent, 3200) == 0);
    for (size_t i=0; i<3200; ++i) {
        silent[i] = i%2 ? 1 : -1;
        const size_t skip = silentPrefix(silent, 3200);
        assert(skip % 8 == 0 && skip <= i);
        if (i < 120) assert(skip == 0);
        else assert(i-skip >= 120 && i-skip < 128);
        silent[i] = 0;
    }
    assert(!joinReady(10 * 256, 0));
    assert(joinReady(16 * 256, 180000));
    assert(!joinReady(16 * 256, 180001));
    assert(joinReady(22 * 256, 250000));
    constexpr size_t total = 309 * 256;
    constexpr size_t batch = 6 * 256;
    assert(!shouldQueue(0, initialSamples - 1, 0, total));
    assert(shouldQueue(0, initialSamples, 0, total));
    assert(shouldQueue(0, 256, 0, 256));

    // First slot filled at frame 30. With headroom, wait until frame
    // 54 for the second slot. The next attention pass must come later.
    for (int frames : {201, 271, 309, 368, 380}) {
        auto plan = chibi::acousticPlan(frames);
        const int available = plan.end(0, frames);
        for (int f = 36; f <= 54; f += 6)
            assert(!plan.due(available, f + 2, frames));
        assert(plan.due(available, 60 + 2, frames));
    }
    assert(!shouldQueue(initialSamples, initialSamples + 3 * batch, 222000, total));
    assert(shouldQueue(initialSamples, initialSamples + 4 * batch, 216000, total));
    assert(shouldQueue(initialSamples, initialSamples + 3 * batch, 222000, 200 * 256));
    assert(!shouldQueue(initialSamples, initialSamples + 3 * batch, 222000, 201 * 256));
    // Slower callbacks (e.g. servo I/O) must release the second slot early.
    assert(shouldQueue(initialSamples, initialSamples + 3 * batch, 190000, total));
    assert(shouldQueue(initialSamples, initialSamples + batch, 154999, total));
    constexpr size_t queued = initialSamples + 4 * batch;
    assert(!shouldQueue(queued, queued + 3 * batch, 240000, total));
    assert(shouldQueue(queued, queued + 4 * batch, 240000, total));
    assert(shouldQueue(queued, queued + 4096, 190000, total));
    assert(!shouldQueue(queued, queued + batch, 155000, total));
    assert(shouldQueue(queued, queued + 1, 300000, queued + 1));
    assert(!shouldQueue(queued, queued, -1, queued));
    // There can still be two occupied slots just before attention starts.
    assert(waitForSlot(11776, 78 * 256 - 512, 210000));
    assert(waitForSlot(19456, 126 * 256 - 512, 262000));
    assert(!waitForSlot(queued, queued + 4 * batch, 250000));
    assert(!waitForSlot(queued, queued + 5 * batch, 285001));
    assert(waitForSlot(queued, queued + 5 * batch, 285000));
    std::puts("Streaming queue thresholds OK");
}
