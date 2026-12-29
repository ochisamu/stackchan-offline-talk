// K151 kana front end. Fast pitch/boundary labels from sizumita/LexiBit-Yomi.
// Inference uses ailog's ESP32-S3 INT8 kernels (Apache-2.0).
#include "../chibi.hpp"
#include "../student/compute.h"
#include <string>
#include <string_view>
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
static_assert(regions[1].size == noiseOffset + noiseFrames * 256 * sizeof(float));
extern "C" void student_prepare();
extern "C" int student_render(const int8_t*,const int8_t*,const char*,float,int16_t*,int,Stream,void*);
extern "C" void student_tables(const float*,bool);
extern "C" void student_stats(int*);
static const uint8_t *base[3]{};
#ifdef ESP_PLATFORM
extern "C" bool check_noise();
extern "C" bool check_fades();
#endif
static bool ready, table=true;
#ifdef ESP_PLATFORM
void requestProgressAt(int64_t) {}
void setKernel(Kernel k) { table = k!=Kernel::Full; }
const char *kernelName(){ return table ? "lexibit" : "lexibit-no-table"; }
#endif

bool verifyWeights() {
    if (ready) return true;
    for (int i=0; i<2; ++i) {
        Region r=regions[i];
#ifdef ESP_PLATFORM
        // The paired ASR model occupies the old 0x833000 region.
        if (r.address == 0x833000) {
            // Only LexiBit is mapped. No access to the retired noise sectors.
            r={0xe10000,noiseOffset,1503258815u};
        }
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
#ifdef ESP_PLATFORM
    if(!check_noise() || !check_fades())return false;
#endif
    return ready=true;
}

struct Mora { int c,v,level=1,boundary=0; };
constexpr int Limit=48;
// Compile the canonical mora list into a direct lookup. Column zero holds
// single kana. Other columns are the small kana that can form a digraph.
constexpr int smallColumn(unsigned k) {
    switch(k) {
        case 1: return 1; case 3: return 2; case 5: return 3; // ァィゥ
        case 7: return 4; case 9: return 5; // ェォ
        case 67: return 6; case 69: return 7; case 71: return 8; // ャュョ
        case 78: return 9; // ヮ
        default: return 0;
    }
}
struct Pair { uint8_t c,v; };
struct KanaIndex {
    Pair rows[91][10]{};
    static constexpr unsigned code(const char *p) {
        return ((p[1]&63)*64 + (p[2]&63)) - 0xa0;
    }
    constexpr KanaIndex() {
        for (auto &k:kana) {
            int col=k.text[3] ? smallColumn(code(k.text+3)) : 0;
            rows[code(k.text)][col]={uint8_t(k.c),uint8_t(k.v)};
        }
    }
};
static constexpr KanaIndex indexByKana{};

// The LM normally emits phonetic kana already. In unsegmented hiragana
// only contract familiar spellings. A blanket o+u rule breaks きょお|うれしい.
// Match the original spelling so a conversion never feeds the next rule.
static unsigned spokenVowel(string_view prefix,unsigned u,const char *next) {
    // Only inspect the right context for words whose target is medial.
    if (u==U'う') {
        static constexpr string_view keep[]={"おもう","さそう","おそう","よそう","つどう","まどう"};
        for (auto word:keep) if (prefix.ends_with(word)) return u;
        if ((prefix.ends_with("とう") && (!strncmp(next,"きょう",9) ||
            !strncmp(next,"さん",6) || !strncmp(next,"ふ",3))) ||
            (prefix.ends_with("おう") && !strncmp(next,"む",3)) ||
            (prefix.ends_with("こう") && (!strncmp(next,"えん",6) || !strncmp(next,"しよう",9))))
            return U'お';
        static constexpr string_view words[]={
            "どう","そう","おはよう","ありがとう","きょう","きのう","ほんとう",
            "おめでとう","しょう","じょう","しよう","いこう","みよう","たべよう",
            "あそぼう","やすもう","がんばろう","かえろう","だろう","やろう","なろう"
        };
        for (auto word:words) if (prefix.ends_with(word)) return U'お';
        if (prefix=="もう" || prefix=="こう" || prefix=="よう") return U'お';
    } else if (u==U'い') {
        if ((prefix.ends_with("えい") && (!strncmp(next,"が",3) || !strncmp(next,"ご",3))) ||
            (prefix.ends_with("へい") && !strncmp(next,"き",3)) ||
            (prefix.ends_with("せい") && !strncmp(next,"かい",6)) ||
            (prefix.ends_with("てい") && !strncmp(next,"ねい",6)) ||
            (prefix.ends_with("れい") && !strncmp(next,"ぞうこ",9)) ||
            prefix.ends_with("せんせい") || prefix.ends_with("きれい") || prefix.ends_with("ていねい"))
            return U'え';
    }
    return u;
}

struct Input {
    string key;
    Mora m[Limit];
    int n=0;
    bool parse(const char *text) {
        constexpr uint8_t pause=0xff, prolong=0x5c;
        uint8_t units[2*Limit+1]{};
        size_t count=0;
        const char *start=text;
        while (*text) {
            unsigned u;
            if (uint8_t(*text)<128) u=uint8_t(*text++);
            else {
                if ((uint8_t(*text)&0xf0)!=0xe0 || (text[1]&0xc0)!=0x80 ||
                    (text[2]&0xc0)!=0x80) return false;
                u=((text[0]&15)<<12)|((text[1]&63)<<6)|(text[2]&63);
                text+=3;
            }
            // A space separates words without forcing a silent interval.
            if (u==' ' || u=='\t' || u==0x3000) { start=text; continue; }
            if (u=='.'||u==','||u=='!'||u=='?'||u=='\r'||u=='\n'||
                u==0x3002 || u==0x3001 || u==0xff01 || u==0xff1f) {
                if (count && units[count-1]!=pause) {
                    if (count==2*Limit) return false;
                    units[count++]=pause;
                }
                start=text;
                continue;
            }
            if (count==2*Limit) return false;
            if (u==U'う' || u==U'い')
                u=spokenVowel(string_view(start,text-start),u,text);
            if (u>=0x3041&&u<=0x3096) u+=96;
            if (u<0x30a1 || u>0x30fc || u==0x30fb) return false;
            units[count++]=uint8_t(u-0x30a0);
            if (u<=0x30f6) u-=96;
            char unit[3]={char(0xe0|(u>>12)),char(0x80|((u>>6)&63)),char(0x80|(u&63))};
            key.append(unit,3);
        }
        if (count>=5 && units[4]==(U'ハ'-0x30a0) &&
            (key.starts_with("こんにちは") || key.starts_with("こんばんは"))) {
            units[4]=U'ワ'-0x30a0;
            key.replace(12,3,"わ");
        }
        int vowel=0;
        for (size_t i=0;i<count;) {
            unsigned k=units[i++];
            if (k==pause) {
                if (n) m[n-1].boundary=5;
                continue;
            }
            if (n>=Limit) return false;
            if (k==prolong) {
                if (!vowel) return false;
                m[n++]={0,vowel};
                continue;
            }
            const auto &row=indexByKana.rows[k];
            int col=smallColumn(units[i]);
            if (col && row[col].v) ++i;
            else col=0;
            Pair match=row[col];
            if (!match.v) return false;
            m[n++]={match.c,match.v};
            if (match.v>=8 && match.v<=12) vowel=match.v;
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
#ifdef ESP_PLATFORM
    student_tables(nullptr,table);
#else
    student_tables(reinterpret_cast<const float*>(base[1]+noiseOffset),table);
#endif
    int n=student_render(reinterpret_cast<const int8_t*>(base[0]),nullptr,
                         seq.c_str(),speed,pcm,maxFrames*256,stream,context);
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
