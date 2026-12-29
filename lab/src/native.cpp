// SPDX-License-Identifier: Apache-2.0
// A separate Wasm instance for each loaded engine. Sample its linear data
// extent, not JS heap, browser RSS or the microcontroller's PSRAM.
#include <emscripten.h>
#include <unistd.h>
#include <cstdint>
#include <string>
#include <memory>
#include <cstdio>
#include <malloc.h>
#define API extern "C" EMSCRIPTEN_KEEPALIVE
API int extent(){return static_cast<int>(reinterpret_cast<uintptr_t>(sbrk(0)));}
API int live(){return mallinfo().uordblks;}
#ifdef LAB_ASR
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "reading.h"
static std::unique_ptr<chibi_asr::Recognizer> rec;
static float pcm[16000*12];
static char out[2048];
static chibi_asr::ModelBuffer data;
API unsigned char *reserve_model(unsigned bytes){
    if(bytes==0||bytes>9000000||data.data||rec)return nullptr;
    data.size=bytes;
    data.data=static_cast<uint8_t*>(memalign(64,bytes));
    return data.data;
}
API int init(){
    try{
        chibi_asr::set_num_threads(1);
        rec=std::make_unique<chibi_asr::Recognizer>(std::move(data),0,true);
        return rec->config().encoder_layers;
    }catch(std::exception &e){puts(e.what());return 0;}
}
API float* samples(){return pcm;}
API const char* run(int n){
    if(n<=0||n>16000*12||!rec)return nullptr;
    try{
        chibi_asr::RecognizeOptions opts;
        opts.streaming_enc=rec->config().encoder_layers==4;
        auto v=rec->recognize(pcm,n,nullptr,opts);
        if(v.kana.empty())return "";
        if(to_hiragana(v.kana,out,sizeof out))return out;
    }catch(std::exception &e){puts(e.what());}
    return nullptr;
}
#else
#include "chibi.hpp"
static int16_t wave[chibi::maxFrames*256+16384];
API int init(){return chibi::verifyWeights()?1:0;}
API int16_t* samples(){return wave;}
API int run(const char *text){
    size_t n=0;
    if(!chibi::synthesize(text,wave,n,nullptr,text,1.f))return 0;
    return int(n);
}
#endif
