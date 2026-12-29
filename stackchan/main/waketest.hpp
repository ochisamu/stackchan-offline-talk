#pragma once
// Feed test PCM over USB without opening the mic or exporting any room audio.
void wakeReplay(int samples,bool turn=false,bool second=false,int timed=0){
    if(!wakeWeights || samples<320 || samples>96000)return;
    auto pcm=allocate<int16_t>(samples);
    if(!pcm)return;
    logText("WAKE:send\n");
    int offset=0;
    while(offset<samples*2){
        int n=usb_serial_jtag_read_bytes((uint8_t*)pcm.get()+offset,samples*2-offset,pdMS_TO_TICKS(1200));
        if(n<=0){logText("WAKE:short\n");return;}
        offset+=n;pollPowerButton();
    }
    if(second){
        auto &r=standbyMic;
        auto tmp=allocate<int16_t>(r.slots*r.width);
        if(!tmp)return;
        r.ring=tmp.get();r.consumed=2;r.gate={};
        auto count=r.review.submitted;
        bool hit=false;int decision=-1;
        for(int i=0;i<samples+6400;i+=blockSamples){
            auto p=r.at(r.consumed++);
            for(int j=0;j<blockSamples;j++)p[2*j]=p[2*j+1]=i+j<samples?pcm.get()[i+j]:0;
            r.check(p,false);pollPowerButton();
            if(r.review.done && r.review.finish(false,true)){hit=true;decision=i/16+80+r.review.elapsed;break;}
        }
        r.ring=nullptr;
        char line[150];snprintf(line,sizeof line,"WAKE_TEST:hit=%d checks=%u ms=%u peak=%u exit=%d ready=%d z3=%d z6=%d\n",hit?1:-1,unsigned(r.review.submitted-count),unsigned(r.review.elapsed),unsigned(r.gate.peak),r.review.exitLayer,decision,int(CallProbe::logits[0]*100),int(CallProbe::logits[1]*100));logText(line);
        return;
    }
    auto mem=allocate<uint8_t>(sizeof(Keyword)+16);
    if(!mem)return;
    auto &net=*new((void*)((uintptr_t(mem.get())+15)&~uintptr_t(15)))Keyword;
    if(timed){
        // Timed diagnostic. Feed PCM at mic cadence and run both classifiers
        // concurrently. No mic recording, transcript, or audible response.
        auto &r=standbyMic;
        auto tmp=allocate<int16_t>(r.slots*r.width);
        if(!tmp){net.~Keyword();return;}
        r.ring=tmp.get();r.consumed=2;r.gate={};
        net.baseline=timed==1;
        auto retried=r.retried;
        int response=-1,layer=0,i=0;
        auto t=esp_timer_get_time();
        while(esp_timer_get_time()-t<samples*1000000LL/rate+3500000){
            pollPowerButton();
            bool ready=r.completed();
            if(ready)layer=r.review.exitLayer;
            if(!ready && esp_timer_get_time()-t>=(i+blockSamples)*1000000LL/rate){
                auto p=r.at(r.consumed++);
                for(int j=0;j<blockSamples;j++)p[2*j]=p[2*j+1]=i+j<samples?pcm.get()[i+j]:0;
                i+=blockSamples;
                for(int k=0;k<4;k++)net.push(p+640*k);
                ready=net.scan(wakeWeights,wakeThreshold);
                if(ready && net.accelerated)layer=-1;
                if(!ready && i<samples+6400 && r.check(p)){ready=true;layer=-2;}
            }
            if(ready){
                setListeningLight(1);
                response=int((esp_timer_get_time()-t)/1000);
                break;
            }
            if(i>=samples+6400 && !r.review.done)break;
            vTaskDelay(pdMS_TO_TICKS(5));
        }
        r.review.finish(true);r.review.compareOld=false;r.waiting=r.span=0;r.ring=nullptr;
        net.~Keyword();
        char line[100];snprintf(line,sizeof line,"WAKE_TEST:hit=%d exit=%d version=%d replayed=%u\n",response,layer,timed,unsigned(r.retried-retried));
        logText(line);
        setListeningLight(0);
        return;
    }
    bool instant=false;float best=-100;int hit=-1,worst=0;
    int16_t buf[640];
    for(int j=0;j<samples/320+20;j++){
        for(int k=0;k<320;k++)buf[2*k]=buf[2*k+1]=j*320+k<samples?pcm.get()[j*320+k]:0;
        auto t=esp_timer_get_time();
        net.push(buf);
        if(j%4==3){
            if(net.scan(wakeWeights,wakeThreshold) && hit<0){hit=(j+1)*20;instant=net.instant;}
            best=std::max(best,net.score);
        }
        worst=std::max(worst,int(esp_timer_get_time()-t));
        if((j&15)==0){pollPowerButton();vTaskDelay(1);}
    }
    char msg[90];snprintf(msg,sizeof(msg),"WAKE_TEST:hit=%d best=%d max_us=%d early=%d\n",hit,int(100*best),worst,int(instant));logText(msg);
    net.~Keyword();mem.reset();
    if(turn){
        if(hit>0)wakeTurn(pcm.get(),samples,hit,instant);
        logText("CALL:done\n");
    }
}
