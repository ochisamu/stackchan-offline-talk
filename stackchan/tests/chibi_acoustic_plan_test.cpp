#include "../chibi/acoustic_plan.hpp"
#include "../chibi/chibi.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using namespace chibi;
    for (int frames = 90; frames <= maxFrames; ++frames) {
        auto plan = acousticPlan(frames);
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
    std::printf("Acoustic schedules: 90..%d frames OK\n", maxFrames);
}
