#pragma once
#include <algorithm>

// VAD has already finalized the turn. Trim only continuous near-digital
// silence at the two edges, retaining 160 ms around even faint sounds.
// Ordinary room noise leaves the original pre-roll and tail untouched.
struct AsrSpan {
    const float *data;
    int samples;
    static constexpr int frame=320, leftFrames=20, rightFrames=15;
    static constexpr int maxTrim=(leftFrames+rightFrames)*frame;
};
inline AsrSpan asrSpan(const float *x, int n) {
    constexpr int frame = AsrSpan::frame, guard = 8;
    if (n % frame || n < 2 * guard * frame) return {x, n};
    auto quiet = [&](int index) {
        const float *p = x + index * frame;
        float energy = 0;
        for (int i = 0; i < frame; ++i) energy += p[i] * p[i];
        return energy <= frame * .00035f * .00035f;
    };
    const int count = n / frame;
    int left = 0, right = 0;
    while (left < std::min(AsrSpan::leftFrames+guard, count) && quiet(left)) ++left;
    while (right < std::min(AsrSpan::rightFrames+guard, count) && quiet(count-1-right)) ++right;
    if (left + right >= count) return {x,n};
    int skip = std::max(0, left-guard) * frame;
    return {x+skip, n-skip-std::max(0,right-guard)*frame};
}
