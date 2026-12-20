#include "../main/neck_pose.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using namespace neck_pose;
    assert(!valid(-1, yawZero, 20, 1003));
    assert(!valid(500, -1, 20, 1003));
    assert(!valid(500, pitchZero, 0, 0));  // continuous rotation mode
    assert(!valid(500, pitchZero, 20, 590));
    assert(!valid(500, pitchZero, 20, 1024));
    assert(!valid(500, 1010, 20, 1023));
    assert(valid(982, yawZero, 20, 1003));
    assert(valid(770, pitchZero, 20, 1003));
    assert(!arrived(982, next(982, yawZero)));  // stalled
    int cases = 0;
    for (int home : {yawZero, pitchZero, 20, 1000}) {
        for (int start = 20; start <= 1003; ++start) {
            int pos = start;
            for (int i = 0; !arrived(pos, home); ++i) {
                assert(i < 24);
                const int goal = next(pos, home);
                assert(valid(goal, home, 20, 1003));
                assert(std::abs(goal - pos) <= step);
                assert(std::abs(goal - home) < std::abs(pos - home));
                pos = goal;
            }
            ++cases;
        }
    }
    std::printf("Neck home paths checked: %d\n", cases);
}
