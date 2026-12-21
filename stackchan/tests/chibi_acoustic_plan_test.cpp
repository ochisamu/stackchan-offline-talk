#include "../chibi/acoustic_plan.hpp"
#include "../chibi/chibi.hpp"
#include <cassert>
#include <cstdio>

static void checkSchedule(bool continuation) {
    using namespace chibi;
    for (int frames = 90; frames <= maxFrames; ++frames) {
        auto plan = acousticPlan(frames, continuation);
        if (continuation && frames >= 100 && frames <= 230) {
            const int initial = plan.end(0, frames);
            for (int f = 12; f <= 24; f += 6)
                assert(!plan.due(initial, f + 2, frames));
            assert(plan.due(initial, 32, frames));
        } else {
            assert(plan.first == (frames > 200 ? 66 : 48));
        }
        int available = 0, attended = 0;
        for (int f = 0; f < frames; f += 6) {
            const int needed = std::min(frames, f + 8);
            if (plan.due(available, needed, frames)) {
                const int end = plan.end(available, frames);
                const int hi = std::min(frames, end + 3);
                assert(available < end && end <= frames);
                if (needed <= available) {
                    assert(hi > attended);
                    attended = hi;
                } else {
                    // Only the initial segment may need both passes together.
                    assert(!available || attended == hi);
                    attended = hi;
                    available = end;
                }
            }
            assert(needed <= available && available <= attended && attended <= frames);
        }
        assert(available == frames);
    }
}

int main() {
    checkSchedule(false);
    checkSchedule(true);
    std::printf("Single and split acoustic schedules: 90..%d frames OK\n", chibi::maxFrames);
}
