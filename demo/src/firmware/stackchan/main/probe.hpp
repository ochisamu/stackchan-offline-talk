#pragma once
// The recognizer is owned by exactly one task. Set this hook only during
// keyword review and clear it before handing the recognizer to the turn.
extern "C" void asr_call_probe(bool (*fn)(int,const float *,int,int));
struct CallProbe {
    static inline int accepted=0;
    static inline float logits[2]={};

    static inline bool baseline=false;
    // A second, positive-only head. Compare extrema across ordered
    // quarters of the name, so a similar vowel alone is not enough.
    // Process one channel at a time to keep the ASR worker stack small.
    static bool quarter(int layer,const float *input,int frames){
        const int start=layer==3?12:10;
        const int n=frames-start-(layer==3?9:7);
        if(n<8)return false;
        struct Model {float scale,bias;int8_t w[2560];};
        static const Model models[]={
        #include "quarter_weights.inc"
        };
        const auto &model=models[layer-3];
        float mean[70],inv[70];
        input+=start*256;
        for(int i=0;i<n;++i){
            float a=0,b=0;
            for(int j=0;j<256;++j){
                float v=input[i*256+j];a+=v;b+=v*v;
            }
            mean[i]=a/256.f;
            inv[i]=1.f/sqrtf(std::max(1.e-6f,b/256.f-mean[i]*mean[i]));
        }
        float sum=0;
        for(int j=0;j<256;++j){
            float high=-1.e6f,low=1.e6f;
            const int8_t *w=model.w+j;
            int i=0;
            for(int part=0;part<4;++part){
                float hi=-1.e6f,lo=1.e6f;
                const int end=i+n/4+int(part<n%4);
                for(;i<end;++i){
                    float v=(input[i*256+j]-mean[i])*inv[i];
                    hi=std::max(hi,v);lo=std::min(lo,v);
                }
                high=std::max(high,hi);low=std::min(low,lo);
                sum+=hi*w[(2+part)*256]+lo*w[(6+part)*256];
            }
            sum+=high*w[0]+low*w[256];
        }
        return sum*model.scale+model.bias>=1.5f;
    }
    static bool classify(int layer,const float *input,int frames,int d){
        if(d!=256 || frames<24 || frames>70 )return false;
        if(!baseline && (layer==3 || layer==4) && quarter(layer,input,frames)){
            accepted=layer;return true;
        }
        if(layer!=3 && layer!=6)return false;
        const int idx=layer==6;
        #include "call_weights.inc"
        // Drop the first 10 and last 7 context rows. Normalize each remaining
        // row independently, then pool over the full word and its thirds.
        const int count=frames-17;
        float acc[6][256]={};
        std::fill_n(acc[1],256,-1e6f);
        int sizes[3]={};
        for(int i=0;i<count;i++){
            int part=(i<(count+2)/3)?0:(i<count-count/3?1:2);
            ++sizes[part];
            auto x=input+(i+10)*256;
            float mean=0,sum=0;
            for(int j=0;j<256;j++){mean+=x[j];sum+=x[j]*x[j];}
            mean/=256.f;
            float inv=1.f/sqrtf(std::max(.000001f,sum/256.f-mean*mean));
            for(int j=0;j<256;j++){
                float z=(x[j]-mean)*inv;
                acc[0][j]+=z;
                acc[1][j]=std::max(acc[1][j],z);
                acc[2][j]+=z*z;
                acc[3+part][j]+=z;
            }
        }
        float dot=0;
        for(int j=0;j<256;j++){
            float avg=acc[0][j]/count;
            acc[0][j]=avg;
            acc[2][j]=sqrtf(std::max(0.f,acc[2][j]/count-avg*avg));
            for(int k=0;k<3;k++)acc[3+k][j]/=sizes[k];
            for(int k=0;k<6;k++)dot+=acc[k][j]*weights[idx][k*256+j];
        }
        logits[idx]=dot*scales[idx]+bias[idx];
        if(logits[idx]<(idx?.9f:2.2f))return false;
        accepted=layer;
        return true;
    }
};
