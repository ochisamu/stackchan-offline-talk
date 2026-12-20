#pragma once
#include <algorithm>
#include <cstdlib>

namespace neck_pose {
// K151 StackChan-BSP servo_init() units are 5/16 degree per step.
constexpr int yawZero = 460, pitchZero = 620;
constexpr int deadband = 9, step = 48, excursion = 16;
constexpr bool valid(int pos, int home, int lo, int hi) {
    return lo >= 0 && lo < hi && hi <= 1023 && home >= lo && home <= hi && home <= 1000 &&
           pos >= lo && pos <= hi;
}
inline int next(int pos, int home) {
    return pos + std::clamp(home - pos, -step, step);
}
inline bool arrived(int pos, int goal) {
    return std::abs(pos - goal) <= deadband;
}
} // namespace neck_pose
