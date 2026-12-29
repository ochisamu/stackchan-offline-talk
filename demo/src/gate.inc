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
