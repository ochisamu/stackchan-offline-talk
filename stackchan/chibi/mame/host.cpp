// SPDX-License-Identifier: Apache-2.0
#include "chibi.hpp"
#include <iostream>
#include <string>

int main() {
    if (!chibi::verifyWeights()) {
        std::cerr << "Missing or mismatched encoder, front end or decoder\n";
        return 1;
    }
    std::string line;
    static int16_t pcm[576 * 256];
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        size_t samples = 0;
        bool ok = chibi::synthesize(line.c_str(), pcm, samples, nullptr, line.c_str(), 1.f, nullptr, nullptr);
#ifndef K151_MAME_TEACHER
        if (!ok || !samples) return 2;
        std::cout.write(reinterpret_cast<char *>(pcm), samples * sizeof(int16_t));
#else
        (void)ok; // The teacher emits a feature record and stops before synthesis.
#endif
    }
    return std::ferror(stdout) ? 3 : 0;
}
