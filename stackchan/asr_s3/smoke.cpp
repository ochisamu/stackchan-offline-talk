#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "chibi_asr/fast_math.h"
#include <cstdio>
#include <cstdlib>
#include "reading.h"
#include <fstream>
#include <vector>
// Cover the SiLU table edges and the unbounded tail on both workers.
// A zero projection makes each output equal to its prescribed bias.
static bool check_silu_rows() {
    using namespace chibi_asr;
    constexpr int n=1024, k=256, rows=81;
    alignas(16) static uint8_t packed[n*k/2]{};
    alignas(16) static int8_t x[rows*k]{}, result[rows*n];
    float xs[rows]{}, ws[n]{}, wm[n]{}, bias[n], scale[rows], mid[rows];
    float expected[n], ref_mid;
    int8_t ref[n];
    const auto &lut=silu_lut();
    for (int j=0; j<n; ++j) {
        float v=bias[j]=float(j%257-128)/8.f;
        expected[j]=v<=SiluLut::XMIN ? 0.f : v>=SiluLut::XMAX ? v :
            lut.tab[int((v-SiluLut::XMIN)*SiluLut::INV_STEP+0.5f)];
    }
    const float ref_scale=quantize_row_asym_s8(expected,n,n,ref,&ref_mid);
    matmul_q4_row_fused_act_quant(x,xs,nullptr,rows,k,packed,ws,wm,nullptr,bias,
                                  n,ACT_SILU,result,scale,mid);
    for (int i=0; i<rows; ++i)
        if (scale[i]!=ref_scale || mid[i]!=ref_mid || std::memcmp(result+i*n,ref,n)) return false;
    return true;
}

int main(int argc,char **argv) {
    if(argc<3) return 1;
    chibi_asr::set_num_threads(2);
    chibi_asr::Recognizer rec(chibi_asr::load_model_file(argv[1]), 0, true);
    if (!check_silu_rows()) return 5;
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
