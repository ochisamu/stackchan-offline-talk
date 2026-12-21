// Host test. Run from .cache/chibi-lab with phrases.tsv on stdin.
#include "chibi.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

struct Sink {
    int16_t *pcm;
    std::vector<int16_t> queued;
    bool finished = false;
    static bool push(void *arg, size_t count, size_t total) {
        auto &self = *static_cast<Sink *>(arg);
        assert(!self.finished && count > self.queued.size());
        assert(count <= 256 * chibi::maxFrames);
        assert(std::equal(self.queued.begin(), self.queued.end(), self.pcm));
        self.queued.assign(self.pcm, self.pcm + count);
        assert(count <= total);
        self.finished = count == total;
        return true;
    }
};

int main() {
    static int16_t reference[256 * chibi::maxFrames], pcm[256 * chibi::maxFrames];
    std::string line;
    std::getline(std::cin, line);
    int cases = 0, exact = 0, peak = 0;
    double minimum = 1;
    while (std::getline(std::cin, line)) {
        auto i = line.find('\t'), j = line.rfind('\t');
        assert(i < j);
        auto caption = line.substr(i + 1, j - i - 1), reading = line.substr(j + 1);
        size_t n, m;
        Sink sink{pcm, {}};
        bool ok = chibi::synthesize(reading.c_str(), reference, n, nullptr, caption.c_str(), .93f);
        bool streamed =
            chibi::synthesize(reading.c_str(), pcm, m, nullptr, caption.c_str(), .93f, Sink::push, &sink);
        assert(ok && streamed && n == m && sink.finished && n == sink.queued.size());
        assert(std::equal(sink.queued.begin(), sink.queued.end(), pcm));
        ++cases;
        exact += std::equal(reference, reference + n, pcm);
        double aa = 0, ab = 0, bb = 0;
        for (size_t k = 0; k < n; ++k) {
            aa += reference[k] * reference[k];
            ab += reference[k] * pcm[k];
            bb += pcm[k] * pcm[k];
            peak = std::max(peak, std::abs(int(pcm[k])));
        }
        // The stream can ramp down ahead of a loud peak that appears late.
        assert(aa > 0 && bb > 0 && peak <= 30000);
        minimum = std::min(minimum, ab / std::sqrt(aa * bb));
        assert(minimum >= .999);
    }
    assert(cases);
    size_t count = 0;
    bool cancelled = chibi::synthesize("こんにちわ", pcm, count, nullptr, "こんにちは", 1.f,
                                       [](void *, size_t, size_t) { return false; });
    assert(!cancelled && count == 0);
    std::printf("cases %d exact %d peak %d min cosine %.8f\n", cases, exact, peak, minimum);
}
