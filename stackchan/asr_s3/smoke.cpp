#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "chibi_asr/fast_math.h"
#include <cstdio>
#include <cstdlib>
#include "reading.h"
#include "src/ctc.h"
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

#ifdef ASR6_TEST_ENCODER
namespace chibi_asr {
namespace detail { bool cancel_after_attention=false; }
using Outputs = std::vector<std::vector<uint8_t>>;
static Outputs *capture = nullptr;
void check_encoder_output(const float *data, size_t n) {
    if (!capture) return;
    const auto *bytes = reinterpret_cast<const uint8_t *>(data);
    capture->emplace_back(bytes, bytes+n*sizeof(float));
}
} // namespace chibi_asr
#endif

int main(int argc,char **argv) {
    if(argc<3) return 1;
    chibi_asr::set_num_threads(2);
    chibi_asr::Recognizer rec(chibi_asr::load_model_file(argv[1]), 0, true);
    if (!check_silu_rows()) return 5;
#ifdef ASR6_TEST_ENCODER
    if (!chibi_asr::detail::check_kana_ranking()) return 6;
#endif
    float pcm[16000]{};
    if(!rec.recognize(pcm,16000).kana.empty()) return 3;
    pcm[4000]=.2f;
    rec.continue_decode=[](void *) { return false; };
    try { rec.recognize(pcm,16000); return 4; }
    catch(const chibi_asr::Cancelled &) {}
    rec.continue_decode=nullptr;
    chibi_asr::RecognizeOptions opts;
    opts.streaming_enc = rec.chunk_model();
    const bool verify = std::getenv("ASR6_VERIFY_STREAM") != nullptr;
    const bool profile = std::getenv("ASR6_TIMES") != nullptr;
    for(int i=2;i<argc;i++) {
        std::ifstream in(argv[i],std::ios::binary|std::ios::ate);
        if(!in || in.tellg()<=0 || in.tellg()>16000*4*12 || in.tellg()%4) return 2;
        std::vector<float> x(in.tellg()/4);
        in.seekg(0);in.read(reinterpret_cast<char*>(x.data()),x.size()*4);
        chibi_asr::Timings tm;
        chibi_asr::Result expected;
#ifdef ASR6_TEST_ENCODER
        chibi_asr::Outputs batch, replay;
        if (verify && (opts.streaming_enc || rec.config().encoder_layers==12)) chibi_asr::capture = &batch;
#endif
        if (verify) {
            auto reference=opts;
#ifdef ASR6_TEST_ENCODER
            // Compare with a teacher that recomputes every mel and convolution.
            reference.independent_frontend=true;
#endif
            expected=rec.recognize(x.data(),x.size(),nullptr,reference);
        }
#ifdef ASR6_TEST_ENCODER
        chibi_asr::capture = nullptr;
#endif
        const bool rewind = verify && opts.streaming_enc && rec.paired_model() &&
                            rec.config().stream_chunk == 20 &&
                            x.size() >= 25600 && x.size() <= 40000 && i%2;
        if (verify && opts.streaming_enc) {
            // A changed gain invalidates even an otherwise complete chunk.
            if (i==2 && x.size()>=16000) {
                auto changed=x;
                changed[0]+=.01f;
                rec.preview_encoder(changed.data(),changed.size());
                auto fresh=rec.recognize(x.data(),x.size(),&tm,opts);
                if (tm.encoded_prefix || (tm.shared_frames && tm.full_context==1) || fresh.kana!=expected.kana) return 7;
            }
            const int limit = rec.paired_model() ? 40000 : 96000;
            if (rewind) {
                // A late gain correction inside chunk two must leave the
                // first chunk usable, with exactly its old causal history.
                auto changed=x;
                changed[17600]+=.01f;
                rec.preview_encoder(changed.data(),15040);
                rec.preview_encoder(changed.data(),23040);
            } else {
                for (int n=13760;n<int(x.size()) && n<=limit;n+=1280)
                    rec.preview_encoder(x.data(),n);
            }
            if (rec.paired_model() && x.size()>40000) {
                // Exercise incremental teacher work, cancellation and exact
                // rejection of a changed conditioned prefix on the final pass.
                int checks=0;
                rec.decode_context=&checks;
                rec.continue_decode=[](void *p) { return ++*static_cast<int *>(p)<12; };
                try { rec.preview_teacher(x.data(),40001); }
                catch (const chibi_asr::Cancelled &) {}
                rec.continue_decode=nullptr;
                rec.decode_context=nullptr;
                for (int n=40001;n<int(x.size());n+=7680) rec.preview_teacher(x.data(),n);
                auto prefix=x;
                if (i%2) prefix[0]+=.001f;
                else if (i%4==2 && x.size()<160000) prefix[36000]+=.001f;
                rec.preview_teacher(prefix.data(),int(prefix.size()));
                if (!(i%2)) {
                    // Abort a provisional full pass before attention. The
                    // caller still owns the exact audio when it resumes.
                    rec.continue_decode=[](void *) { return false; };
                    try { rec.recognize(x.data(),x.size(),nullptr,opts); return 11; }
                    catch (const chibi_asr::Cancelled &) {}
                    rec.continue_decode=nullptr;
#ifdef ASR6_TEST_ENCODER
                    // A second cancellation after attention must preserve
                    // the same prefix. The shared frame check below also
                    // rejects a silent fallback to an uncached full pass.
                    if (expected.frames <= 200) {
                        chibi_asr::detail::cancel_after_attention=true;
                        try { rec.recognize(x.data(),x.size(),nullptr,opts); return 12; }
                        catch (const chibi_asr::Cancelled &) {}
                        if (chibi_asr::detail::cancel_after_attention) return 13;
                    }
#endif
                }
            }
        }
#ifdef K151_FULL_Q3
        else if (verify) {
            for (int n=15360;n<int(x.size());n+=6400) {
                if (n==15360) {
                    auto changed=x;
                    changed[0]+=.03f;
                    rec.preview_teacher(changed.data(),n);
                } else rec.preview_teacher(x.data(),n);
            }
        }
#endif
        else if (verify) {
            // A pause followed by more speech must discard provisional scores.
            // Interrupt after the first whole tile, then vary both gain and DC.
            if (x.size()>=19200) {
                int checks=0;
                rec.decode_context=&checks;
                rec.continue_decode=[](void *arg) { return ++*static_cast<int *>(arg)<3; };
                try { rec.preview(x.data(),19200); } catch(const chibi_asr::Cancelled &) {}
                rec.continue_decode=nullptr;
                rec.decode_context=nullptr;
            }
            for (int n=19200;n<int(x.size()) && n<=38400;n+=5120) {
                std::vector<float> prefix(x.begin(),x.begin()+n);
                if (n==19200) for (float &v:prefix) v=v*1.27f+.00001f;
                rec.preview(prefix.data(),n);
            }
        }
#ifdef ASR6_TEST_ENCODER
        if (verify && (opts.streaming_enc || rec.config().encoder_layers==12)) chibi_asr::capture = &replay;
#endif
        auto r=rec.recognize(x.data(),x.size(),&tm,opts);
#ifdef ASR6_TEST_ENCODER
        chibi_asr::capture = nullptr;
        if (batch!=replay) {
            std::fprintf(stderr, "Encoder mismatch for %s\n",argv[i]);
            return 9;
        }
#endif
        if (rewind && tm.encoded_prefix!=20) return 14;
        if (verify && opts.streaming_enc && tm.full_context==1 && bool(i%2)==bool(tm.shared_frames))
            return 10;
        if (verify && opts.streaming_enc && tm.encoded_prefix) {
            if (tm.encoded_prefix > r.frames || tm.encoded_prefix % rec.config().stream_chunk)
                return 8;
        }
        if (verify && (r.kana!=expected.kana || r.frames!=expected.frames ||
                       tm.reused_rows>tm.preview_rows)) {
            std::fprintf(stderr,"Streaming mismatch for %s\n",argv[i]);
            return 6;
        }
        if (profile) {
            if (rec.paired_model()) std::fprintf(stderr,"ROUTE\t%d\t%.5f\t%s\n",tm.full_context,tm.frame_loss,argv[i]);
            std::fprintf(stderr, "%s\t%d\t%.3f\t%.3f\t%.3f\t%.3f\n",
                         argv[i],r.frames,tm.fbank_ms,tm.subsample_ms,tm.encoder_ms,tm.ctc_ms);
        }
        char text[1024]{};
        bool ok=to_hiragana(r.kana,text,sizeof text);
        printf("%s\t%s\n",argv[i],ok?text:"");
    }
}
