#pragma once
#include "cnn106.inc"
#include "cues106.inc"
static int supports106(const uint8_t *seq,int len,int cls){
    uint32_t hash=0;int hits=0;
    for(int i=1;i<len-1;i++){
        int c=seq[i];
        unsigned val=c>=65 && c<=150?c-60:3;
        hash=(hash>>7)|(val<<14);
        if(i<3)continue;
        uint32_t key=((uint32_t)cls<<21)|hash;
        unsigned a=0,b=sizeof(agree106)/sizeof(*agree106);
        while(a<b){
            unsigned mid=(a+b)/2;
            if(agree106[mid]==key){hits++;break;}
            if(agree106[mid]<key)a=mid+1;else b=mid;
        }
    }
    return hits;
}

// 2 width-3 convolutional layers. Keep three positions, pool before classification.
// Q activations range from 0 to 127, corresponding to ReLU6.
static inline int8_t conv106(const int8_t *x,const int8_t *w,int n,float scale,float bias){
    int d=dot(w,x,n);
    float v=d*scale+bias;
    return v<=0?0:v>=6?127:(int8_t)(v*(127.f/6.f)+.5f);
}
static int predict106(const uint8_t *seq,int len,int prior,int *weak){
    if(len<5 || len>40 || prior==65 || prior==66)return prior;
    _Alignas(16) int8_t pool[112]={0},ring[3*48]={0},window[64]={0};
    for(int i=0;i<=len;i++){
        memmove(ring,ring+48,96);
        if(i==len)memset(ring+96,0,48);
        else {
            for(int k=0;k<3;k++){
                int j=i+k-1;
                int c=j<0 || j>=len?0:seq[j];
                int sym=c<=2?c:c>=65 && c<=150?c-60:3;
                memcpy(window+20*k,cn_e+20*sym,20);
            }
            for(int t=0;t<48;t++){
                int8_t u=conv106(window,cn_a+t*64,64,cn_as[t],cn_ab[t]);
                ring[96+t]=u;if(u>pool[t])pool[t]=u;
            }
        }
        if(i)for(int t=0;t<64;t++){
            int8_t u=conv106(ring,cn_b+t*144,144,cn_bs[t],cn_bb[t]);
            if(u>pool[48+t])pool[48+t]=u;
        }
    }
    float best=-1e10f,second=best;
    int cls=0;
    for(int t=0;t<99;t++){
        int sum=dot(cn_c+112*t,pool,112);
        float v=sum*cn_cs[t]+cn_cb[t];
        if(v>best){second=best;best=v;cls=t;}
        else if(v>second)second=v;
    }
#ifdef TRACE106
    printf("%d %d %.3f\n",prior,cls,best-second);
#endif
    // A first-person introduction belongs to the name-memory path.
    if(cls==96){
        static const uint8_t owner[][5]={
            {3,124,79,110}, // ぼくの
            {4,143,95,87,110}, // わたしの
            {3,74,140,110}, // おれの
            {4,88,118,147,110}, // じぶんの
            {3,124,79,74}, // ぼくお
            {4,143,95,87,74}, // わたしお
            {3,74,140,74}, // おれお
        };
        for(unsigned k=0;k<sizeof(owner)/sizeof(owner[0]);k++)
            for(int j=1;j+owner[k][0]<len;j++)
                if(!memcmp(seq+j,owner[k]+1,owner[k][0]))return prior;
    }
    if(cls==prior || cls==65 || cls==66)return prior;
    if(!cls)return (prior==63 && best-second>=8.f)?0:prior;
    // The same object can have opposite outcomes: a bug fixed vs still broken.
    // Score the ending before reusing a bag-of-grams label.
    if((prior==2 && cls==67) || (prior==67 && cls==2) ||
       ((prior==5 || prior==21) && cls==68))return best-second>1.f?cls:prior;
    int hits=supports106(seq,len,cls);
    float threshold=prior?4.f:(hits>=3?.6f:hits==2?1.8f:hits==1?2.6f:5.f);
    if(!prior && weak && hits && best-second>.4f)*weak=cls;
    if(best-second<threshold || (cls==1 && best-second<2.6f))return prior;
    return cls;
}
// Check uncertain labels against the shorter colloquial form. Never remove
// a negation or a verb ending. This costs at most one extra CNN evaluation.
static int classify106(const uint8_t *seq,int len,int prior){
    int weak=0;
    int main=predict106(seq,len,prior,&weak);
    if(main || !weak || len<8 || len>40)return main;
    uint8_t shortform[40];int n=0;
    for(int i=0;i<len;i++){
        if(i>=3 && i<len-3 && seq[i]==0x4c)continue; // が
        shortform[n++]=seq[i];
    }
    if(n<len && predict106(shortform,n,0,NULL)==weak)return weak;
    return 0;
}
