#include "../../ralomi/tail_plan.hpp"
#include <cassert>

using namespace ralomi;

int main() {
    // The adapter accepts at most 15 s of 16 kHz PCM. Every frame
    // count must consume each complete CTC step once and in order.
    for (int frames = 4; frames <= 1500; ++frames) {
        int steps = frames / 4;
        auto plan = planTail(steps);
        assert(plan.prefix >= 0 && plan.windows >= 0 && plan.windows <= 3);
        if (!plan.windows) {
            assert(plan.prefix == steps / TailPlan::regular);
            continue;
        }
        assert(plan.prefix + plan.windows == steps / 25 && steps % 25);
        int pos = plan.prefix * 25;
        while (plan.windows) {
            int n = plan.next(steps - pos);
            assert(n > TailPlan::regular && n <= TailPlan::maximum);
            int end = (pos + n) * 4;
            assert(end <= frames);
            pos += n;
            --plan.windows;
        }
        assert(pos == steps);
    }
    assert(planTail(25).windows == 0);
    assert(planTail(32).windows == 1);
    assert(planTail(33).windows == 0);
    assert(planTail(55).prefix == 1 && planTail(55).windows == 1);
    assert(planTail(64).windows == 2);
    assert(planTail(96).windows == 3);
    assert(planTail(122).windows == 0);
}
