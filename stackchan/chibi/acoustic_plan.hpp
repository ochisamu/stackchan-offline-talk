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
    // Larger attention matrices need more playback headroom. Prime a
    // longer first segment, then keep each subsequent job short.
    if (frames > 280)
        return {78, 72, 18};
    if (frames > 200)
        return {60, 72, 12};
    return {48, 54, 6};
}
} // namespace chibi
