// SPDX-License-Identifier: Apache-2.0
#include <emscripten.h>
#include <string>
#include <memory>
#include <fstream>
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "reading.h"
#include "chibi.hpp"
#include "utterance.hpp"
extern "C" {
#include "turn_memory.h"
}
#include "rates.hpp"
#include "probe.hpp"
using namespace std;
static TurnMemory memory{};
alignas(64) static unsigned char ext[2520896];
alignas(64) static int8_t detectors[136400];
static Host host;
static Keyword net;
static CallGate gate;
static unsigned blocks;
static int candidate;

static unique_ptr<chibi_asr::Recognizer> rec;
static klm* lm;
alignas(64) static unsigned char model[3145648];
static char out[1024];
static int16_t wave[chibi::maxFrames*256+16384];
static float input[16*16000];
static Utterance vad;
#define API extern "C" EMSCRIPTEN_KEEPALIVE
API int init(){
 try{
    chibi_asr::set_num_threads(1);
    if(!ifstream("model.bin",ios::binary).read((char*)model,sizeof(model))) return 1;
    lm=klm_open(model,sizeof(model));
    if(!lm)return 2;
    if(!ifstream("dialogue.bin",ios::binary).read((char*)ext,sizeof ext))return 5;
    auto b=ext+KLM_EXT_BYTES;
    auto j=b+KLM_THIRD_BYTES;
    auto c=j+324128+267280;
    static_assert(KLM_EXT_BYTES+KLM_THIRD_BYTES+324128+267280+235536+369024==sizeof ext);
    if(!klm_attach(lm,ext,KLM_EXT_BYTES)||!klm_add_third(lm,b,KLM_THIRD_BYTES)||
       !klm_journal(lm,j,324128,j+324128,267280)||!klm_add105(lm,c,c+235536))return 6;
    if(!ifstream("wake.bin",ios::binary).read((char*)detectors,sizeof detectors))return 7;
    studentWeights=detectors+54560;
    roomWeights=studentWeights+54560;
    if(!chibi::verifyWeights())return 3;
    rec=make_unique<chibi_asr::Recognizer>(chibi_asr::load_model_file("asr.bin"),0,true);
    return 0;
 }catch(exception &e){puts(e.what());return 4;}
}
API float* samples(){return input;}
API int16_t* audio(){return wave;}
API int reset_vad(){vad=Utterance{};return vad.init();}
API int listen(int offset){
 if(offset<0||offset+320>16*16000)return -1;
 int16_t lr[640];
 for(int k=0;k<320;k++)lr[2*k]=lr[2*k+1]=int16_t(clamp(input[offset+k]*32767.f,-32767.f,32767.f));
 auto r=vad.push(lr);
 return int(r)*10+int(vad.started())+2*int(vad.tailReady());
}
API int first(){return vad.firstSample();}
API int last(){return vad.endSample();}
API const char* recognize(int start,int end){
 if(!rec||start<0||end<=start||end>16*16000)return "";
 try{
    auto result=rec->recognize(input+start,end-start);
    if(to_hiragana(result.kana,out,sizeof out))return out;
 }catch(exception &e){puts(e.what());}
 return "";
}
// K151 pre-roll. Provide the missing left context without delaying capture.
// The mono signal is already conditioned by the browser. Do not copy a
// desktop mic through the embedded stereo gain controller a second time.
API const char* decode_turn(){
 const int start=vad.firstSample(),end=vad.endSample(),pad=vad.padSamples();
 if(!pad)return recognize(start,end);
 if(!rec||start<0||end<=start||end>16*16000||pad<0||pad>16000)return "";
 std::vector<float> clip(pad+end-start);
 std::copy(input+start,input+end,clip.begin()+pad);
 try{
    auto result=rec->recognize(clip.data(),clip.size());
    if(to_hiragana(result.kana,out,sizeof out))return out;
 }catch(exception &e){puts(e.what());}
 return "";
}
API void forget(){memory={};klm_reset(lm);}
API int pathway(){return klm_path(lm);}
API const char* reply(const char*text){
 if(!lm)return "";
 int ids[82],n=klm_encode(lm,text,ids,82);
 if(n<=0)return "";
 int i=0;
 int prefix=turn_prepare(&memory,lm,ids,n,int64_t(emscripten_get_now()*1000),&i);
 n+=prefix;
 for(int attempt=0;attempt<2;attempt++){
  if(attempt){i=0;klm_reset(lm);}
  klm_baseline(lm,attempt);
  for(;n-i>KLM_BATCH;i+=KLM_BATCH)if(klm_prefill(lm,ids+i,KLM_BATCH)<0){forget();return "";}
  int tok=klm_prompt(lm,ids+i,n-i,nullptr),last=-1,run=0;
  out[0]=0;
  for(int k=0;k<40&&tok>=0&&tok!=3;++k){
   run=tok==last?run+1:1;last=tok;
   if((run>=4&&klm_path(lm)>=6)||klm_append(lm,tok,out,sizeof out)){tok=-1;break;}
   tok=klm_step(lm,tok,nullptr);
  }
  klm_baseline(lm,0);
  if(tok==3&&out[0]){
   turn_save(&memory,lm,ids+prefix,n-prefix,prefix,out,int64_t(emscripten_get_now()*1000));
   return out;
  }
  if(prefix||klm_path(lm)<6)break;
 }
 forget();return "";
}
static bool publish(void*,size_t ready,size_t total){
 EM_ASM({if(Module['pcm'])Module['pcm']($0,$1,$2);},wave,ready,total);
 return true;
}
API int say(const char*text){
 size_t n=0;
 return chibi::synthesize(text,wave,n,nullptr,text,1.f,publish,nullptr)?int(n):0;
}
API void reset_wake(){net.reset();gate={};blocks=2;host.span=candidate=0;}
// A single Wasm worker serializes PCM arrival. Keep exactly the same two
// staggered FFT grids and rate verification as the Device 113 standby loop.
API int scan(int at){
 if(at<0||at>16*16000-320)return 0;
 int16_t* dst=host.at(blocks)+(net.ticks&3)*640;
 for(int i=0;i<320;i++)dst[2*i]=dst[2*i+1]=int16_t(clamp(input[at+i]*32767.f,-32767.f,32767.f));
 net.push(dst);
 candidate=max(candidate,gate.push(dst));
 if(net.ticks&3)return 0;
 blocks++;
 if(net.scan(detectors,4.4f))return 1;
 int span=candidate;candidate=0;
 if(span&&blocks>=5){
  host.callEnd=blocks;host.span=span;host.step=0;host.total=0;
 }
 if(host.verifyCall())return 2;
 return span&&blocks>=5?-min(int(blocks-2),(span+28)/4):0;
}
API int review(int start,int end){
 if(start<0||start>=end||end>16*16000||end-start>32*1280)return 0;
 CallProbe::accepted=0;CallProbe::logits[0]=CallProbe::logits[1]=-100.f;
 asr_call_probe(CallProbe::classify);
 auto text=recognize(start,end);
 asr_call_probe(nullptr);
 if(CallProbe::accepted)return CallProbe::accepted;
 if(!strncmp(text,"ねえ",6)||!strncmp(text,"ねー",6))text+=6;
 for(auto target:{"すたっくちゃん","すたくちゃん","すたっくちゃーん","すたっくちゃあん","すたっくちやん"})
  if(!strcmp(text,target))return 12;
 return 0;
}
