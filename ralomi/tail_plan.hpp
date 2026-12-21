#pragma once

namespace ralomi {
// Balance complete CTC steps over as few sweeps of the weights as possible.
// For more than 56 steps even the smallest split is at least 28 steps.
struct TailPlan {
    static constexpr int regular = 25, maximum = 56;
    int windows;

    constexpr int next(int remaining) const {
        return (remaining + windows - 1) / windows;
    }
};

constexpr TailPlan planTail(int steps) {
    if (steps <= TailPlan::regular) return {0};
    return {(steps + TailPlan::maximum - 1) / TailPlan::maximum};
}
} // namespace ralomi
