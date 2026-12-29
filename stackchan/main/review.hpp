#pragma once
// A short, isolated burst can be a call even when the small CNN is uncertain.
// Track the quieter background separately. Stationary noise and long speech
// do not start a decoder on every block.
struct CallGate {
    float floor=35;
    int age=0,quiet=0,strong=0,seen=0;
    uint32_t peak=0;
    int push(const int16_t* frame){
        double energy=0;
        for(int ch=0;ch<2;ch++){
            int64_t sum=0,sq=0;
            for(int i=ch;i<640;i+=2){
                int s=frame[i];sum+=s;sq+=int64_t(s)*s;
            }
            energy=std::max(energy,(double(sq)-double(sum)*sum/320.)/320.);
        }
        float rms=sqrtf(energy);
        peak=std::max(peak,uint32_t(rms));
        ++seen;
        if(seen==1)floor=std::clamp(rms,8.f,140.f);
        bool active=rms>=std::max(age?29.f:48.f,floor*(age?1.75f:2.35f));
        if(!age || age>105 || rms<floor){
            float step=rms<floor?.18f:(active?.008f:.024f);
            floor+=step*(std::clamp(rms,8.f,2.5f*floor)-floor);
        }
        if(active){++strong;quiet=0;}
        if(age||active){age=std::min(age+1,120);if(!active)++quiet;}
        if(quiet<10)return 0;
        int span=age-quiet;
        bool test=strong>=6 && span>=10 && span<=80;
        strong=age=quiet=0;
        return test?span:0;
    }
};

#include "probe.hpp"
struct CallReview {
    int exitLayer=0;
    bool compareOld=false;
    SemaphoreHandle_t done=nullptr;
    std::atomic<bool> cancel{false};
    float *audio=nullptr;
    int samples=0;
    UBaseType_t callerPriority=0;
    // The shared ASR worker on core 0 runs at priority 5. The queue
    // owner must preempt it, exactly as during an ordinary mic turn.
    void restore(){
        if(callerPriority<6)vTaskPrioritySet(nullptr,callerPriority);
    }
    bool matched=false;
    uint32_t submitted=0,endBlock=0,elapsed=0;
    static bool nameOnly(const char *s){
        if(!strncmp(s,"ねえ",6))s+=6;
        else if(!strncmp(s,"ねー",6))s+=6;
        for(auto p:{"すたっくちゃん","すたくちゃん","すたっくちゃーん","すたっくちゃあん","すたっくちやん"}){
            auto n=strlen(p);
            if(!strncmp(p,s,n) && (!s[n] || !strcmp(s+n,"。")))return true;
        }
        return false;
    }
    static void run(void *arg){
        auto &r=*static_cast<CallReview*>(arg);
        char text[512]{};
        auto t=esp_timer_get_time();
        CallProbe::accepted=0;
        CallProbe::logits[0]=CallProbe::logits[1]=-100.f;
        CallProbe::baseline=r.compareOld;
        asr_call_probe(CallProbe::classify);
        bool ok=!r.cancel.load() && ralomi_open() &&
            ralomi_decode_open(r.audio,r.samples,text,sizeof(text),[](void *p){
               return !static_cast<CallReview*>(p)->cancel.load();
            },&r);
        asr_call_probe(nullptr);
        r.exitLayer=CallProbe::accepted?CallProbe::accepted:12;
        ralomi_close();
        r.matched=!r.cancel.load() && (CallProbe::accepted || (ok && nameOnly(text)));
        r.elapsed=(esp_timer_get_time()-t)/1000;
        free(r.audio);r.audio=nullptr;
        xSemaphoreGive(r.done);
        vTaskDelete(nullptr);
    }
    bool finish(bool abort=false,bool wait=false){
        if(!done)return false;
        if(abort)cancel.store(true);
        if(!xSemaphoreTake(done,abort||wait?portMAX_DELAY:0))return false;
        vSemaphoreDelete(done);done=nullptr;restore();
        return !abort && matched;
    }
    void start(const int16_t *pcm,int n,uint32_t end){
        if(done)return;
        int pad=320*10;
        audio=static_cast<float*>(heap_caps_calloc(n+pad,sizeof(float),external));
        if(!audio)return;
        samples=n+pad;
        conditionForAsr(pcm,n,audio+pad);
        recoverQuietEnd(audio,samples);
        matched=false;cancel.store(false);endBlock=end;
        callerPriority=uxTaskPriorityGet(nullptr);
        if(callerPriority<6)vTaskPrioritySet(nullptr,6);
        done=xSemaphoreCreateBinary();
        if(!done || xTaskCreatePinnedToCore(run,"callcheck",32768,this,1,nullptr,1)!=pdPASS){
            if(done)vSemaphoreDelete(done);
            done=nullptr;free(audio);audio=nullptr;restore();return;
        }
        ++submitted;
    }
};
