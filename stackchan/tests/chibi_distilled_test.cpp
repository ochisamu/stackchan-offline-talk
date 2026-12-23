// Run in the directory containing the K151 voice regions. With K151_LEXIBIT,
// expose the released e10000.bin as 833000.bin for the host loader.
#include "../chibi/chibi.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static bool report(const char *event) {
    if (event) std::puts(event);
    return true;
}

int main(int argc, char **argv) {
    if (!chibi::verifyWeights()) return 1;
    const char *phrases[] = {"こんにちわ", "おはよう！", "おなかがすいたんだね。ごはんにしよう。",
                             "さむいね。あたたかくしてね。", "おつかれさま。すこしやすもうね。",
                             "すたっくちゃんだよ。よろしくね。", "きょうわいいてんきだね。",
#ifdef K151_LEXIBIT
                             "あめなんだね。おでかけなら。かさおわすれずにね",
                             "あめなんだね。おでかけなら。かさおわすれずにね。いってらっしゃい",
#endif
    };
    int index = 0;
    for (auto text : phrases) {
        std::vector<int16_t> baseline;
        for (int i = 0; i < 2; ++i) {
            std::vector<int16_t> pcm(chibi::maxFrames * 256);
            size_t n = 0;
            if (!chibi::synthesize(text, pcm.data(), n, report)) return 2;
            assert(n >= 2400 && n <= pcm.size() && n % 256 == 0);
            pcm.resize(n);
            double energy = 0;
            for (int v : pcm) {
                assert(std::abs(v) < 32767);
                energy += double(v) * v;
            }
            assert(std::sqrt(energy / n) > 500);
            if (i == 0) baseline = pcm;
            else assert(pcm == baseline);
        }
        if (argc == 2) {
            auto name = std::string(argv[1]) + "/" + std::to_string(index) + ".pcm";
            auto *file = std::fopen(name.c_str(), "wb");
            if (!file || std::fwrite(baseline.data(), 2, baseline.size(), file) != baseline.size()) return 3;
            std::fclose(file);
        }
        ++index;
    }
}
