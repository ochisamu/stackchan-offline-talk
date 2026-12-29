#pragma once
// All mic requests belong to this loop. Only completed blocks enter the
// classifier, and at most two slots are ever owned by the DMA reader.
#include "review.hpp"
struct Standby {
    CallGate gate;
    CallReview review;
    bool rescued=false;
    uint32_t recovered=0;
    static_assert(blockFrames==4 && rate==16000);
    static constexpr int slots=64, width=2*blockSamples;
    int16_t *ring=nullptr;
    Keyword *net=nullptr;
    uint32_t consumed=0,starves=0,worst=0,hits=0,restarts=0;
    int64_t next=0,deadline=0;
    int16_t *at(uint32_t k){return ring+(k%slots)*width;}
    bool queue(uint32_t k){return M5.Mic.record(at(k),width,rate,true);}
    // Candidates reference finished ring slots only. The worker gets a
    // private copy on dispatch. Never reuse an overwritten or stale span.
    struct Span { uint32_t end; int blocks; };
    Span pending[2]{};
    int waiting=0;
    uint32_t queued=0,retried=0;
    // Check the isolated word at three rates. One pass per 80 ms
    // block, independent of the shared ASR worker and its waiting list.
    uint32_t callEnd=0;
    int span=0,step=0;
    float total=0;
    bool verifyCall(){
        if(!span)return false;
        WakePhase phase;
        const int speed=step==0?16:step==1?12:20;
        int16_t tmp[640];
        const int available=std::min(span+18,int(callEnd-2)*4);
        for(int h=64;h>0;--h){
            if(7*320+(h-1)*320*speed/16>=available*320)continue;
            for(int i=0;i<320;++i){
                int back=7*320+(320*h-i)*speed/16;
                int16_t *p=at(callEnd-1-(back-1)/1280)+2*(1279-(back-1)%1280);
                bool keep=back<=available*320;
                tmp[2*i]=keep?p[0]:0;tmp[2*i+1]=keep?p[1]:0;
            }
            phase.push(tmp);
        }
        float score=(phase.predict(studentWeights,true)+phase.predict(roomWeights))*.5f;
        if(!(score>=1.25f)){span=0;return false;}
        total+=score;
        if(++step<3)return false;
        span=0;
        if(total<8.4f)return false;
        // Preserve any question already being spoken, starting at this
        // candidate's own boundary, even if ASR is checking an older one.
        review.endBlock=callEnd;
        return true;
    }
    void release(){
        span=0;
        waiting=0;
        review.finish(true);
        if(ring)stopMic();
        free(ring);ring=nullptr;
        if(net){net->~Keyword();free(net);net=nullptr;}
        next=esp_timer_get_time()+220000;
    }
    bool open(){
        ring=(int16_t*)heap_caps_malloc(width*slots*sizeof(int16_t),external);
        void *work=heap_caps_aligned_alloc(16,sizeof(Keyword),external);
        net=work?new(work)Keyword:nullptr;
        gate={};rescued=false;consumed=0;worst=starves=0;
        if(!ring||!net || !M5.Mic.begin() || !queue(0) || !queue(1)){
            release();next+=2500000;return false;
        }
        setListeningLight(0);
        deadline=esp_timer_get_time()+850000;
        return true;
    }
    int16_t *pop(){
        if(M5.Mic.isRecording()>=2)return nullptr;
        if(!M5.Mic.isRecording())++starves;
        if(!queue(consumed+2)){deadline=0;return nullptr;}
        deadline=esp_timer_get_time()+850000;
        return at(consumed++);
    }
    bool poll(){
        if(!ring){
            if(esp_timer_get_time()>=next && !open())logText("WAKE:mic_error\n");
            return false;
        }
        if(esp_timer_get_time()>deadline){++restarts;release();logText("WAKE:timeout\n");return false;}
        if(completed()){
            rescued=true;++recovered;++hits;
            logText("WAKE:second\n");return true;
        }
        auto pcm=pop();
        if(!pcm || consumed<=2)return false; // startup pulse
        int64_t t=esp_timer_get_time();
        for(int j=0;j<4;j++)net->push(pcm+640*j);
        bool hit=net->scan(wakeWeights,wakeThreshold);
        if(!hit && check(pcm)){
            hit=rescued=true;
            logText("WAKE:rates\n");
        }
        worst=std::max(worst,(uint32_t)(esp_timer_get_time()-t));
        if(hit){++hits;}

        return hit;
    }
    bool check(const int16_t *pcm,bool fast=true){
        int candidate=0;
        for(int i=0;i<4;i++)candidate=std::max(candidate,gate.push(pcm+640*i));
        if(!candidate || consumed<5)return fast && verifyCall();
        if(fast && studentWeights && roomWeights){
            callEnd=consumed;span=candidate;step=0;total=0;
        }
        Span item{consumed,std::min(int(consumed-2),(candidate+28)/4)};
        if(!review.done){dispatch(item);return fast && verifyCall();}
        if(waiting==2){pending[0]=pending[1];--waiting;}
        pending[waiting++]=item;++queued;return fast && verifyCall();
    }
    void dispatch(Span span){
        auto clip=allocate<int16_t>(width*span.blocks);
        if(!clip)return;
        for(int i=0;i<span.blocks;i++)
            memcpy(clip.get()+width*i,at(span.end-span.blocks+i),width*2);
        review.start(clip.get(),span.blocks*blockSamples,span.end);
    }
    bool completed(){
        if(review.finish()){waiting=0;return true;}
        while(!review.done && waiting){
            auto span=pending[0];pending[0]=pending[1];--waiting;
            const uint32_t age=consumed-span.end;
            if(age>32 || age+span.blocks>slots-2)continue;
            dispatch(span);
            if(review.done)++retried;
        }
        return false;
    }
    // Continue sampling through the change of state, including the tail
    // of the call and the start of an immediately following sentence.
    int lead(int16_t *out){
        int blocks=std::min(18,int(consumed-2));
        if(rescued)blocks=std::min(44,int(consumed-review.endBlock)+2);
        for(int j=0;j<blocks;j++)memcpy(out+j*width,at(consumed-blocks+j),width*2);
        return blocks*4;
    }
    bool read(int16_t *dest) {
        while(esp_timer_get_time()<=deadline){
            pollPowerButton();
            if(auto x=pop()){memcpy(dest,x,width*2);return true;}
            vTaskDelay(1);
        }
        return false;
    }
} standbyMic;
