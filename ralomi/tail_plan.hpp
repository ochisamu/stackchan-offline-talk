#pragma once

namespace ralomi {
// Keep 25-step passes up front. A short final pass rereads the full set
// of weights; absorb it into up to three preceding passes instead. Beyond
// 32 steps the activation traffic outweighed that saving on K151.
struct TailPlan {
    static constexpr int regular = 25, maximum = 32;
    int prefix, windows; // number of regular and extended passes

    constexpr int next(int remaining) const {
        return (remaining + windows - 1) / windows;
    }
};

constexpr TailPlan planTail(int steps) {
    constexpr int extra = TailPlan::maximum - TailPlan::regular;
    const int full = steps / TailPlan::regular;
    const int needed = (steps % TailPlan::regular + extra - 1) / extra;
    if (needed > full || needed > 3) return {full, 0};
    return {full - needed, needed};
}
} // namespace ralomi
