#pragma once
// A pause around the trigger opens a fresh listening window. Without a
// reliable quiet gap retain the whole utterance, including the keyword.
static int boundary(const int16_t *data,int frames){
    float peak=0,quiet=1.e8f,energy[96];
    for(int j=0;j<frames;j++){
        float e=0;
        for(int k=2;k<640;k++){
            int i=j*640+k;
            float d=float(data[i])-data[i-2];e+=d*d;
        }
        energy[j]=e;peak=std::max(peak,e);
        quiet=std::min(quiet,e);
    }
    int flat=0;
    for(int j=std::max(0,frames-26);j<frames;j++){
        if(energy[j]<=std::max(quiet*3.2f,peak*.002f))++flat;else flat=0;
        if(flat>=7)return j-4;
    }
    return 0;
}
static void wakeTurn(const int16_t *replay=nullptr,int samples=0,int hit=0,bool instant=false){
    setListeningLight(1);
    if(!replay){
        standbyMic.review.finish(true);
        instant=!standbyMic.rescued && standbyMic.net->instant;
    }
    wakeForInput();
    screen::caption("");
    screen::show(State::Listening,"どうぞ話してね");
    head.reset();
    auto audio=allocate<int16_t>(captureSamples*2);
    Utterance vad;EarlyAsr early;
    auto &mic=standbyMic;
    if(!audio || !vad.init()){mic.release();retry("VAD_INIT","もう一度話してね");return;}
    auto data=audio.get();
    int pos=std::max(0,hit/20-72)*320;
    auto readBlock=[&](int16_t *dest){
        if(!replay)return mic.read(dest);
        for(int j=0;j<1280;j++,pos++)dest[2*j]=dest[2*j+1]=pos<samples?replay[pos]:0;
        vTaskDelay(1);
        return true;
    };
    int n=0;
    if(!replay)n=mic.lead(data);
    else while(pos<hit*16){readBlock(data+n*640);n+=4;}
    for(int j=0;j<(instant?4:3);j++){
        if(!readBlock(data+n*640)){mic.release();retry("MIC_READ","もう一度話してね");return;}
        n+=4;
    }
    bool second=!replay && mic.rescued;
    int cut=second?0:boundary(data,n);
    if(cut){n-=cut;memmove(data,data+cut*640,n*1280);}
    logText((second||cut)?"WAKE:pause\n":"WAKE:joined\n");
    vad.calibrate(data,4);
    auto res=Utterance::Result::More;
    auto prior=uxTaskPriorityGet(nullptr);
    if(prior<6)vTaskPrioritySet(nullptr,6);
    int first=0;
    while(true){
        for(int j=first;j<n && res==Utterance::Result::More;j++)
            res=vad.push(data+j*640,early.decodingTail());
        early.advance(vad,data);
        if(res!=Utterance::Result::More)break;
        if(head.released(esp_timer_get_time())){res=Utterance::Result::Silence;break;}
        if(vad.started()){screen::secondsLeft=vad.remainingSeconds();screen::tick(vad.meter());}
        first=n;
        if(n+4>captureFrames+10 || !readBlock(data+n*640)){res=Utterance::Result::Error;break;}
        n+=4;
    }
    turnStart=esp_timer_get_time();
    mic.release();
    if(replay)setListeningLight(0);
    vTaskPrioritySet(nullptr,prior);
    char diag[64];snprintf(diag,sizeof diag,"WAKE:empty=%u scan_us=%u\n",unsigned(mic.starves),unsigned(mic.worst));logText(diag);
    called=!second && !cut;
    finishUtterance(res,vad,audio,early);
    called=false;
    if(replay)follow=false;
}
