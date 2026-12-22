// Host-only exporter. Redirect stdout to a little-endian training file.
#ifndef ASR6_DISTILL_TRACE
#error Compile the host recognizer and this file with -DASR6_DISTILL_TRACE
#endif
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    chibi_asr::set_num_threads(1);
    chibi_asr::Recognizer rec(chibi_asr::load_model_file(argv[1]), 0, true);
    if (rec.config().encoder_layers != 6) return 2;
    for (int i = 2; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary | std::ios::ate);
        if (!in || in.tellg() <= 0 || in.tellg() > 16000*4*12 || in.tellg()%4) return 3;
        std::vector<float> x(in.tellg()/4);
        in.seekg(0);
        if (!in.read(reinterpret_cast<char *>(x.data()), x.size()*4)) return 4;
        rec.recognize(x.data(), x.size());
    }
    return std::fflush(stdout) ? 5 : 0;
}
