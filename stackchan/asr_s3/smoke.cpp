#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include <cstdio>
#include <cstdlib>
#include "reading.h"
#include <fstream>
#include <vector>
int main(int argc,char **argv) {
    if(argc<3) return 1;
    chibi_asr::set_num_threads(2);
    chibi_asr::Recognizer rec(chibi_asr::load_model_file(argv[1]), 0, true);
    float pcm[16000]{};
    if(!rec.recognize(pcm,16000).kana.empty()) return 3;
    pcm[4000]=.2f;
    rec.continue_decode=[](void *) { return false; };
    try { rec.recognize(pcm,16000); return 4; }
    catch(const chibi_asr::Cancelled &) {}
    rec.continue_decode=nullptr;
    const bool profile = std::getenv("ASR6_TIMES") != nullptr;
    for(int i=2;i<argc;i++) {
        std::ifstream in(argv[i],std::ios::binary|std::ios::ate);
        if(!in || in.tellg()<=0 || in.tellg()>16000*4*12 || in.tellg()%4) return 2;
        std::vector<float> x(in.tellg()/4);
        in.seekg(0);in.read(reinterpret_cast<char*>(x.data()),x.size()*4);
        chibi_asr::Timings tm;
        auto r=rec.recognize(x.data(),x.size(),&tm);
        if (profile) {
            std::fprintf(stderr, "%s\t%d\t%.3f\t%.3f\t%.3f\t%.3f\n",
                         argv[i],r.frames,tm.fbank_ms,tm.subsample_ms,tm.encoder_ms,tm.ctc_ms);
        }
        char text[1024]{};
        bool ok=to_hiragana(r.kana,text,sizeof text);
        printf("%s\t%s\n",argv[i],ok?text:"");
    }
}
