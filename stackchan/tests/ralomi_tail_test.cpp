#include "../../ralomi/tail_plan.hpp"
#include <cassert>

using namespace ralomi;

int main() {
    // All accepted clip lengths, including incomplete groups of mel frames.
    for (int frames = 0; frames <= 1500; ++frames) {
        int steps = frames / 4;
        auto plan = planTail(steps);
        if (steps <= TailPlan::regular) {
            assert(!plan.windows);
            continue;
        }
        assert(plan.windows == (steps + TailPlan::maximum - 1) / TailPlan::maximum);
        int pos = 0, biggest = plan.next(steps);
        while (plan.windows) {
            int n = plan.next(steps - pos);
            assert(n > TailPlan::regular && n <= TailPlan::maximum);
            assert(n == biggest || n == biggest - 1);
            pos += n;
            assert(pos * 4 <= frames);
            --plan.windows;
        }
        assert(pos == steps);
    }
    assert(planTail(25).windows == 0);
    assert(planTail(26).windows == 1);
    assert(planTail(55).windows == 1);
    assert(planTail(56).windows == 1);
    assert(planTail(57).windows == 2);
    assert(planTail(113).windows == 3);
}
