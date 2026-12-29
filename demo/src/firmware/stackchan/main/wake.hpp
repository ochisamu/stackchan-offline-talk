#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
extern "C" void wakeSpectrum(const float*,float*);
// 64 * 20 ms acoustic context. No text decoding or recording in standby.
inline const int8_t *roomWeights=nullptr;
inline const int8_t *studentWeights=nullptr;
class WakePhase {
    alignas(16) int8_t q[2][1280];
    float features[64][16],hann[320];
    float last=-100,priorRoom=-100;
    unsigned recent=0;
    int filled=0;
    unsigned votes=0;
    static inline int dot(const int8_t *a,const int8_t *b,int n){
#ifdef ESP_PLATFORM
        int out; int k=n/16-1;
        asm volatile(
          "ee.zero.accx\n"
          "ee.vld.128.ip q0, %[a], 16\n"
          "ee.vld.128.ip q1, %[b], 16\n"
          "loopnez %[k], 1f\n"
          "ee.vmulas.s8.accx.ld.ip q0, %[a], 16, q0, q1\n"
          "ee.vld.128.ip q1, %[b], 16\n"
          "1:\n"
          "ee.vmulas.s8.accx q0, q1\n"
          "ee.srs.accx %[out], %[zero], 0\n"
          :[out]"=&a"(out),[a]"+&a"(a),[b]"+&a"(b):[k]"a"(k),[zero]"a"(0):"memory");
        return out;
#else
        int s=0;for(int i=0;i<n;i++)s+=a[i]*b[i];return s;
#endif
    }
public:
    float score=-100,support=-100;
    WakePhase(){for(int i=0;i<320;i++)hann[i]=.5f-.5f*cosf(6.2831853f*i/320.f);}
    void reset(){filled=0;votes=recent=0;priorRoom=last=score=-100;}
    void push(const int16_t *stereo){
        // DC-insensitive selection also works with one disconnected channel.
        int64_t diff[2]={};
        for(int i=2;i<640;i++)diff[i&1]+=abs(int(stereo[i])-stereo[i-2]);
        stereo+=diff[1]>diff[0];
        float x[320],p[257];x[0]=0;
        for(int i=1;i<320;i++)x[i]=(stereo[2*i]-.965f*stereo[2*i-2])*hann[i]/32768.f;
        wakeSpectrum(x,p);
        if(filled==64){memmove(features,features+1,63*sizeof(*features));filled--;}
        static const uint8_t edge[]={3,7,11,16,22,29,37,47,58,71,86,104,125,150,180,214,252};
        for(int b=0;b<16;b++){
            float v=1.e-10f;
            for(int j=edge[b];j<edge[b+1];j++)v+=p[j];
            features[filled][b]=log2f(v);
        }
        ++filled;
    }
    float predict(const int8_t *weights,bool student=false){
        float peak=-100;
        for(int t=0;t<filled;t++)for(float x:features[t])peak=std::max(peak,x);
        if(filled<20 || peak<-11){return -100;}
        auto *in=q[0]+128;
        memset(q[0],0,sizeof(q[0]));
        for(int t=0;t<filled;t++){
            float f[16],avg=0;
            for(int j=0;j<16;j++){f[j]=std::max(student?-16.f:-14.f,features[t][j]-peak);avg+=f[j];}
            for(int j=0;j<16;j++)in[(64-filled+t)*16+j]=int8_t(lrintf((f[j]-avg/16)*(student?4.08f:4.56f)));
        }
        const int c[]={16,32,48,64};
        const int8_t *w=weights;
        for(int l=0;l<3;l++){
            int width=c[l],oc=c[l+1],h=32>>l;
            int8_t *out=q[(l+1)&1]+128;
            memset(out-128,0,128);memset(out+h*oc,0,128);
            const float *scale=reinterpret_cast<const float*>(w+oc*5*width);
            for(int t=0;t<h;t++)for(int j=0;j<oc;j++){
                int r=dot(w+j*5*width,in+(2*t-2)*width,5*width);
                float v=r*scale[j]+scale[oc+j];
                out[t*oc+j]=v<=0?0:v>=6?127:int8_t(v*(127.f/6.f)+.5f);
            }
            w=reinterpret_cast<const int8_t*>(scale+2*oc);
            in=out;
        }
        const float *scale=reinterpret_cast<const float*>(w+512);
        float s=scale[1];
        for(int j=0;j<64;j++)for(int t=0;t<8;t++)s+=scale[0]*(w[j*8+t]*in[t*64+j]);
        return s;
    }
    bool scan(const int8_t *weights,float threshold){
        float s=predict(weights);
        float extra=-100;support=-100;
        if(s>=1.5f){
            if(roomWeights){
                float alt=predict(roomWeights);
                if(alt>=1.5f)extra=(s+alt)*.5f;
            }
            float check=predict(weights+27280);
            support=std::min(s,std::max(check,2*extra-s));
            s=check<1.5f?-100.f:(s+check)*.5f;
        }
        float roomScore=std::min(priorRoom,extra);
        priorRoom=extra;
        recent=((recent<<1)|unsigned(extra>=4.8f))&31;
        score=std::min(last,s);
        bool second=roomScore>=5.5f || (extra>=4.8f && __builtin_popcount(recent)>=4);
        last=s;
        votes=((votes<<1) | unsigned(s>=threshold-.7f))&31u;
        return second || score>=threshold || (s>=threshold-.7f && __builtin_popcount(votes)>=4);
    }
};

// Two timings share the exact same weights. An offset of half a frame
// avoids depending on which side of an FFT boundary the consonant falls.
struct Keyword {
    WakePhase main,offset;
    bool instant=false,accelerated=false,baseline=false;
    // Speech must still be present near the end of this window. Both
    // FFT grids and both students contribute to two consecutive votes.
    float e[64]={},prior=-100,delayed=-100;
    unsigned ticks=0;
    bool between=false;
    // Interleave two 80 ms streams, 40 ms apart. Compare each
    // score only to the previous vote on the same grid.
    // If the original detector fires but both students strongly disagree,
    // allow two more mic blocks for evidence. Full ASR remains available.
    int hold=0;
    float recent=-100;
    bool fastCall(bool check=false){
        if(baseline || !studentWeights || ticks<24)return false;
        float now=0,peak=0;
        for(unsigned k=0;k<64;k++){
            float a=e[(ticks-1-k)&63];
            peak=std::max(peak,a);
            if(k<8)now=std::max(now,a);
        }
        const auto w=studentWeights;
        // Do not spend three more inferences on easy negatives.
        const float lead=main.predict(w,true);
        const float value=(!check && lead<-4.f)?-100.f:(lead+offset.predict(w,true)+
                           main.predict(w+27280,true)+offset.predict(w+27280,true))*.25f;
        recent=value;
        bool hit=ticks>=28 && now*16>=peak && (value+delayed)>=15.8f;
        // At block end only, accept persistent evidence from three
        // student votes plus both original FFT grids.
        if(!hit && (ticks&3)==0 && ticks>=28 && now*16>=peak){
            float support=std::min(main.support,offset.support);
            float average=(value+prior+delayed)/3.f;
            if(support>=2.0f && average>=4.5f && average+support>=8.3f)hit=true;
        }
        delayed=prior;prior=value;
        return hit;
    }
    int16_t pair[640]={};
    float score=-100;
    void reset(){
        main.reset();offset.reset();ticks=0;hold=0;recent=-100;prior=delayed=-100;between=false;memset(e,0,sizeof e);memset(pair,0,sizeof pair);score=-100;
    }
    void push(const int16_t *pcm){
        float peak=0;
        for(int ch=0;ch<2;ch++){
            float sum=0,sq=0;
            for(int i=ch;i<640;i+=2){float x=pcm[i];sum+=x;sq+=x*x;}
            peak=std::max(peak,sq-sum*sum/320.f);
        }
        e[ticks++&63]=peak;
        main.push(pcm);
        memcpy(pair+320,pcm,640);
        offset.push(pair);
        if((ticks&3)==2)between=fastCall();
        memcpy(pair,pcm+320,640);
    }
    bool scan(const int8_t *weights,float threshold){
        bool a=main.scan(weights,threshold);
        bool b=offset.scan(weights,threshold);
        score=std::max(main.score,offset.score);
        // Two overlapping FFT grids must each see agreement between
        // the primary and a second acoustic model before skipping a vote.
        instant=!(a||b) && std::min(main.support,offset.support)>=6.5f;
        bool raw=instant||a||b;
        bool fast=fastCall(raw||hold) || between;
        accelerated=!raw && fast;
        if(!baseline && studentWeights && !fast && (raw||hold)){
            if(recent< -7.5f){
                if(hold>0)--hold;
                else hold=2;
                instant=false;
                return false;
            }
            if(hold){hold=0;instant=true;}
        }
        instant|=accelerated;
        return instant||raw;
    }
};
