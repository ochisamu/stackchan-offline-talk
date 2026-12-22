// Host regression. Input is raw mono f32le, 16 kHz (same format as TESTPACE after its length field).
#include "../main/utterance.hpp"
#include "../main/asr_input.hpp"
#include "../main/asr_edges.hpp"
#include <cstdio>
#include <vector>
int main() {
    std::vector<float> pcm(10*16000);
    size_t n=fread(pcm.data(),sizeof(float),pcm.size(),stdin);
    if(n<640)return 1;
    std::vector<int16_t> x(2*(n+16000));
    for(size_t i=0;i<n;i++) x[2*i]=x[2*i+1]=std::lround(std::clamp(pcm[i],-1.f,1.f)*32767);
    Utterance vad;
    if(!vad.init())return 2;
    vad.calibrate(x.data(),2);
    for(size_t i=0;i+320<=x.size()/2;i+=320)
        if(vad.push(x.data()+2*i)!=Utterance::Result::More)break;
    if(!vad.started())return 3;
    int count=vad.endSample()-vad.firstSample(),pad=vad.padSamples();
    std::vector<float> clip(count+pad);
    const int anchor = asrAnchor(count+pad, pad);
    conditionForAsr(x.data()+2*vad.firstSample(),count,clip.data()+pad,nullptr,anchor);
    fprintf(stderr,"VAD_END elapsed_ms=%d kept_ms=%d pad_ms=%d\n",vad.analyzedMs(),count/16,pad/16);
    const auto span = asrSpan(clip.data(), int(clip.size()));
    return fwrite(span.data,sizeof(float),span.samples,stdout)!=size_t(span.samples);
}
