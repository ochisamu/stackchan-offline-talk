#pragma once
#include "../chibi/acoustic_plan.hpp"
#include <cstddef>
#include <cstdint>

namespace chibi_queue {
constexpr size_t initialSamples = 7168;

// The prefix is already playing. Feed its successor before attention
// blocks the producer, even if the ordinary batch threshold is larger.
constexpr bool joinReady(size_t ready, int64_t leftUs) {
    return ready >= 22 * 256 || (ready >= 16 * 256 && leftUs <= 180000);
}

constexpr bool shouldQueue(size_t queued, size_t ready, int64_t remainingUs, size_t total) {
    if (ready <= queued) return false;
    if (ready == total) return true;
    if (!queued) return ready >= initialSamples;

    // Short replies need the next feed-forward pass at frame 54.
    // Send three batches before it starts. Otherwise collect four
    // batches when possible, as the speaker can only hold two buffers.
    const bool early = queued == initialSamples && chibi::acousticPlan(total / 256).first < 54;
    const size_t target = early || remainingUs <= 190000 ? 4096 : 6144;
    return ready - queued >= target || remainingUs < 155000;
}

// With both slots occupied, a slot may open during an attention pass
// (~110 ms). Near that boundary, publish the five batches already in
// hand before doing more work. The pump keeps polling touch and power.
constexpr bool waitForSlot(size_t queued, size_t ready, int64_t remainingUs) {
    return ready >= queued + 5 * 6 * 256 && remainingUs <= 285000;
}
} // namespace chibi_queue
