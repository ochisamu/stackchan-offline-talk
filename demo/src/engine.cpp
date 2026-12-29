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
#include "klm.h"
}
using namespace std;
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
API const char* reply(const char*text){
 if(!lm)return "";
 klm_reset(lm);int ids[82],n=klm_encode(lm,text,ids,82);
 if(n<=0)return "";
 int i=0;
 for(;n-i>KLM_BATCH;i+=KLM_BATCH)if(klm_prefill(lm,ids+i,KLM_BATCH)<0)return "";
 int tok=klm_prompt(lm,ids+i,n-i,nullptr);
 out[0]=0;
 for(int j=0;j<40&&tok>=0&&tok!=3;++j){
   if(klm_append(lm,tok,out,sizeof out))return "";
   tok=klm_step(lm,tok,nullptr);
 }
 return tok==3?out:"";
}
API int say(const char*text){
 size_t n=0;
 return chibi::synthesize(text,wave,n,nullptr,text,1.f,nullptr,nullptr)?int(n):0;
}
