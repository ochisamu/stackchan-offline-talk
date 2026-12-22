// K151 kana front end. Fast pitch/boundary labels from sizumita/LexiBit-Yomi.
// Inference uses ailog's ESP32-S3 INT8 kernels (Apache-2.0).
#include "../chibi.hpp"
#include "../student/compute.h"
#include <string>
#include <memory>
#include <cstdio>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "spi_flash_mmap.h"
#else
#include <fstream>
#include <zlib.h>
#endif

namespace chibi {
using namespace std;
struct Region { unsigned address,size,crc; };
struct Kana { const char *text; int c,v; };
struct Entry { const char *reading,*labels; };
#include "lex.inc"
extern "C" void student_prepare();
extern "C" int student_render(const int8_t*,const int8_t*,const char*,float,int16_t*,int);
extern "C" void student_tables(const float*,bool);
extern "C" void student_stats(int*);
static const uint8_t *base[3]{};
static bool ready, table=true;
#ifdef ESP_PLATFORM
void requestProgressAt(int64_t) {}
void setKernel(Kernel k) { table = k!=Kernel::Full; }
const char *kernelName(){ return table ? "lexibit" : "lexibit-no-table"; }
#endif

bool verifyWeights() {
    if (ready) return true;
    for (int i=0; i<3; ++i) {
        Region r=regions[i];
#ifdef ESP_PLATFORM
        // ASR6 occupies the tail of the old STT region on this experiment branch.
        if (r.address == 0x833000) r.address = 0xe10000;
        static spi_flash_mmap_handle_t handles[3];
        unsigned pad=r.address & 65535;
        const void *ptr;
        if (spi_flash_mmap(r.address-pad,r.size+pad,SPI_FLASH_MMAP_DATA,&ptr,&handles[i])!=ESP_OK)
            return false;
        base[i]=static_cast<const uint8_t*>(ptr)+pad;
        auto sum=esp_rom_crc32_le(0,base[i],r.size);
#else
        static vector<uint8_t> data[3];
        data[i].resize(r.size);
        char name[24];
        snprintf(name,sizeof name,"%x.bin",r.address);
        if (!ifstream(name,ios::binary).read(reinterpret_cast<char*>(data[i].data()),r.size)) return false;
        base[i]=data[i].data();
        auto sum=crc32(0,base[i],r.size);
#endif
        if (sum!=r.crc) return false;
    }
    student_prepare();
    return ready=true;
}

struct Mora { int c,v,level=1,boundary=0; };
constexpr int Limit=48;
struct Input {
    string key;
    Mora m[Limit];
    int n=0;
    bool parse(const char *text) {
        string s;
        while (*text) {
            if (*text==' '||*text=='.'||*text==','||*text=='!'||*text=='?') {
                if (!s.empty()) s+='|';
                ++text;
                continue;
            }
            if ((uint8_t(*text)&0xf0)!=0xe0 || !text[1] || !text[2]) return false;
            unsigned u=((text[0]&15)<<12)|((text[1]&63)<<6)|(text[2]&63);
            text+=3;
            if (u==0x3002 || u==0x3001 || u==0xff01 || u==0xff1f) {
                if (!s.empty()) s+='|';
                continue;
            }
            if (u>=0x3041&&u<=0x3096) u+=96;
            if (u<0x30a1 || u>0x30fc || s.size()>240) return false;
            char unit[4]={char(0xe0|(u>>12)),char(0x80|((u>>6)&63)),char(0x80|(u&63)),0};
            s+=unit;
            if (u<=0x30f6) {
                u-=96;unit[1]=char(0x80|((u>>6)&63));unit[2]=char(0x80|(u&63));
            }
            key+=unit;
        }
        // The LM normally sends phonetic kana. Keep orthographic greetings
        // pronounced correctly in free text and USB tests as well.
        if (s.starts_with("コンニチハ") || s.starts_with("コンバンハ")) {
            s.replace(12,3,"ワ");
            key.replace(12,3,"わ");
        }
        int vowel=0;
        for (size_t i=0;i<s.size();) {
            if (s[i]=='|') {
                if (n) m[n-1].boundary=5;
                ++i;continue;
            }
            if (n>=Limit) return false;
            if (!s.compare(i,3,"ー")) {
                if (!vowel) return false;
                m[n++]={0,vowel};i+=3;continue;
            }
            const Kana *match=nullptr;
            for (auto &k:kana) {
                if (!s.compare(i,strlen(k.text),k.text)) {match=&k;break;}
            }
            if (!match) return false;
            i+=strlen(match->text);
            m[n++]={match->c,match->v};
            if (match->v>=8 && match->v<=12) vowel=match->v;
        }
        if (n) m[n-1].boundary=0;
        return n>0;
    }
};
struct alignas(16) Temp {
    alignas(16) int8_t a[Limit][64],b[Limit][64],window[192];
    float gain[Limit],next[Limit];
};
static float quant(const float *x,int8_t *dst) {
    float peak=1.e-8f;
    for(int j=0;j<64;j++) peak=max(peak,fabsf(x[j]));
    for(int j=0;j<64;j++) dst[j]=nearest(x[j]*(127.f/peak));
    return peak/127.f;
}
static void predict(Mora *m,int count,Temp &r) {
    const auto *weights=base[1];
    const float *emb=reinterpret_cast<const float*>(weights);
    for(int i=0;i<count;i++) {
        int v=m[i].v;
        int id=m[i].c*8+(v>=35?v-29:(v-8)%5+1);
        r.gain[i]=quant(emb+64*id,r.a[i]);
    }
    weights+=432*64*4;
    auto *src=r.a,*dst=r.b;
    for(int d:{1,1,2,3,1}) {
        auto scale=reinterpret_cast<const float*>(weights+64*192);
        for(int i=0;i<count;i++) {
            float maxGain=r.gain[i];
            for(int k:{i-d,i+d}) if(k>=0&&k<count) maxGain=max(maxGain,r.gain[k]);
            for(int j=0;j<3;j++) {
                int k=i+(j-1)*d;
                auto *to=r.window+j*64;
                if(k<0||k>=count) memset(to,0,64);
                else if(r.gain[k]==maxGain) memcpy(to,src[k],64);
                else {
                    float f=r.gain[k]/maxGain;
                    for(int h=0;h<64;h++) to[h]=nearest(src[k][h]*f);
                }
            }
            float result[64];
            for(int j=0;j<64;j++)
                result[j]=max(0.f,dot<192>(r.window,reinterpret_cast<const int8_t*>(weights)+192*j)*maxGain*scale[j]+scale[64+j]);
            r.next[i]=quant(result,dst[i]);
        }
        swap(src,dst);
        memcpy(r.gain,r.next,count*sizeof(float));
        weights+=64*(192+8);
    }
    auto scale=reinterpret_cast<const float*>(weights+5*64);
    bool dropped=false;
    for(int i=0;i<count;i++) {
        float y[5];
        for(int j=0;j<5;j++)
            y[j]=dot<64>(src[i],reinterpret_cast<const int8_t*>(weights)+j*64)*r.gain[i]*scale[j]+scale[j+5];
        int level=1+int(max_element(y,y+3)-y);
        if(level==3 && (m[i].v>=35||dropped)) level=dropped?1:2;
        if(dropped)level=1;
        m[i].level=level;
        if(level==3)dropped=true;
        if(i+1<count && y[4]>y[3]) {m[i].boundary=3;dropped=false;}
    }
}
static bool voicedOff(int i) {
    switch(i) {
        case 18:case 20:case 22:case 25:case 27:case 32:case 37:case 38:case 39:
        case 40:case 42:case 44:case 48:case 49:case 51:return true;
        default:return false;
    }
}
static bool plan(Input &in,bool &known) {
    for (auto &e:overrides) {
        if(in.key!=e.reading || strlen(e.labels)!=size_t(in.n)) continue;
        known=true;
        for(int j=0;j<in.n;j++) {
            int value=e.labels[j]>='a'?10+e.labels[j]-'a':e.labels[j]-'0';
            in.m[j].level=value&3;
            if (!in.m[j].boundary) in.m[j].boundary=(value&8)?5:(value&4)?3:0;
        }
        return true;
    }
    unique_ptr<Temp> tmp(new(nothrow) Temp);
    if(!tmp)return false;
    for(int i=0,begin=0;i<in.n;i++)if(in.m[i].boundary==5||i+1==in.n) {
        predict(in.m+begin,i-begin+1,*tmp);
        begin=i+1;
    }
    return true;
}
static string phones(Input &in,const char *mark) {
    constexpr char hex[]="0123456789abcdef";
    string s="S 04";
    auto add=[&](int v,int level) {int x=v*4+level;s+=hex[x>>4];s+=hex[x&15];};
    for(int j=0;j<in.n;j++) {
        auto m=in.m[j];
        if(m.c)add(m.c,m.level);
        if((m.v==9||m.v==10)&&voicedOff(m.c)) {
            bool final=m.boundary==5||j+1==in.n;
            if(final?(m.c==20&&m.v==10):(m.level!=3&&voicedOff(in.m[j+1].c)))m.v+=5;
        }
        add(m.v,m.level);
        if(m.boundary)add(m.boundary,0);
    }
    string end=mark;
    if(end.ends_with("？")||end.ends_with("?"))add(6,0);
    else if(end.ends_with("！")||end.ends_with("!"))add(7,0);
    else if(end.ends_with("。")||end.ends_with("."))add(5,0);
    add(2,0);
    return s;
}
bool synthesize(const char *text,int16_t *pcm,size_t &samples,Progress progress,const char *caption,
                float speed,Stream stream,void *context,SentenceTail*) {
    samples=0;
    if(!verifyWeights()||!text||!pcm)return false;
    Input in;
    bool known=false;
    if(!in.parse(text)||!plan(in,known))return false;
    auto seq=phones(in,caption&&*caption?caption:text);
    if(seq.size()>194)return false;
    if(progress&&!progress(known?"LEX:caption":"LEX:cnn")) return false;
    student_tables(reinterpret_cast<const float*>(base[1]+noiseOffset),table);
    int n=student_render(reinterpret_cast<const int8_t*>(base[0]),reinterpret_cast<const int8_t*>(base[2]),
                         seq.c_str(),speed,pcm,maxFrames*256);
    if(n<=0){if(progress)progress(n==-1?"ERROR:workspace":"ERROR:duration");return false;}
    int us[5];
    student_stats(us);
    char msg[148];
    snprintf(msg,sizeof msg,"STAGES:setup=%d enc=%d pro=%d dec=%d voc=%d us\nCHIBI_FRAMES:%d",us[0],us[1],us[2],us[3],us[4],n/256);
    if(progress&&!progress(msg))return false;
    if(stream&&!stream(context,n,n))return false;
    samples=n;
    return true;
}
}
