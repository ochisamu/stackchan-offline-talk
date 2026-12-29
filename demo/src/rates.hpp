#include <cstdio>
#include <vector>
#include <cstdlib>
#include <wake.hpp>
#include "gate.inc"
struct Host {
 struct {uint32_t endBlock;}review;
 int16_t ring[64][2560]{};
 int16_t* at(uint32_t k){return ring[k%64];}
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
};
