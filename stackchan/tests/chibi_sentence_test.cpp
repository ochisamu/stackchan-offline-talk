// Build against chibi.cpp and zlib. Run from the directory with the K151 weights.
#include "chibi.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

namespace {
constexpr auto capacity = chibi::maxFrames * 256;
using Samples = std::vector<int16_t>;
bool accept(void *, size_t ready, size_t total) { return ready <= total && total <= capacity; }
bool stop(void *, size_t, size_t) { return false; }
}

int main() {
    Samples pcm(capacity), reference(capacity);
    // A comma, a final full stop, and short / asymmetric replies all keep
    // the original stream, including its exact PCM and normalization.
    for (auto text : {"こんにちわ", "こんにちわ。", "おつかれさま、すこしやすもおね",
                      "いいよ。よろしくね", "おつかれさま。うん", "うん。たのしみにしてるよ"}) {
        chibi::SentenceTail tail;
        size_t n = 0, m = 0;
        assert(chibi::synthesize(text, reference.data(), n, nullptr, nullptr, 1.f, accept));
        assert(chibi::synthesize(text, pcm.data(), m, nullptr, nullptr, 1.f, accept, nullptr, &tail));
        assert(tail.ids.empty() && n == m && std::equal(reference.begin(), reference.begin() + n, pcm.begin()));
    }
    const char *text = "おつかれさま。すこしやすもおね";
    const char *caption = "おつかれさま。すこしやすもうね。";
    for (auto speed : {1.f, .93f}) {
        for (bool cancel : {true, false}) {
            size_t n = 0;
            chibi::SentenceTail tail;
            assert(chibi::synthesize(text, pcm.data(), n, nullptr, caption, speed, accept, nullptr, &tail));
            assert(n && n <= capacity && tail.ids.size() == tail.pitch.size() && tail.ids.size() > 2);
            assert(tail.ids.front() == 1 && tail.ids.back() == 2);
            assert(tail.frames > 0 && tail.frames * 256u == n && tail.acousticReady);
            const bool done = chibi::synthesize("", pcm.data(), n, nullptr, nullptr, speed,
                                                cancel ? stop : accept, nullptr, &tail);
            assert(tail.frames > 0 && tail.acousticReady);
            if (done) assert(tail.frames * 256u == n);
            assert(done != cancel && tail.ids.empty() && n <= capacity && (cancel ? !n : n > 0));
        }
    }
    std::puts("Sentence fallback, continuation and cancellation passed");
}
