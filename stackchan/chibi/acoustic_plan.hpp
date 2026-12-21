#pragma once
#include <algorithm>

namespace chibi {
// The vocoder advances six frames at a time and needs two extra rows
// for interpolation. Start the next attention pass before running out
// of spectra, keeping the feed-forward pass on a separate callback.
struct AcousticPlan {
    int first, following, advance;

    constexpr int end(int start, int frames) const {
        int stop = start + (start ? following : first + 2);
        return stop + 20 > frames ? frames : stop;
    }
    constexpr bool due(int available, int needed, int frames) const {
        return available < frames && (available < needed || available == needed + advance);
    }
};

constexpr AcousticPlan acousticPlan(int frames) {
    // For longer utterances start attention at frame 60, after the
    // second enqueue at frame 54. Run feed-forward at frame 72.
    if (frames > 200)
        return {66, 72, 6};
    return {48, 54, 6};
}
} // namespace chibi
