/* Original fixed-shape causal LM. W8A8 projections, FP32 attention/KV/RMSNorm.
 * PIE dot adapted from sanoTTS-jp (MIT, licenses/sanoTTS-jp-MIT.txt).
 * Not a GGUF/llama.cpp implementation. No network or dynamic executable model.
 */
#include "klm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif
#ifndef KLM_LAYERS
#define KLM_LAYERS 4
#endif
#define L KLM_LAYERS
_Static_assert(L==4 || L==5,"unsupported KLM layers");
#ifndef KLM_DIM
#define KLM_DIM 192
#define KLM_HEADS 6
#define KLM_FF 512
#endif
#define D KLM_DIM
#define H KLM_HEADS
#define F KLM_FF
_Static_assert((D==192 && H==6 && F==512) || (D==256 && H==8 && (F==768 || F==1024)), "unsupported KLM shape");
#ifdef KLM_BPE
#define V 1024
#define T 96
#define TOKEN_STRIDE 40
_Static_assert(D==256 && H==8 && (F==768 || F==1024), "unsupported BPE shape");
#else
#define V 128
#define T 128
#endif
#define HD (D/H)
#ifdef KLM_S3_PROJECT
#include "lm_project.h"
#endif
typedef struct {
    const int8_t *w;
    const float *scale;
    int rows,cols;
#ifdef KLM_S3_PROJECT
    int dma_ready;
#endif
} Matrix;
typedef struct { const float *n1,*n2; Matrix qkv,o,up,down; } Block;
struct klm {
    const uint32_t *chars;
#ifdef KLM_BPE
    uint32_t single_chars[V];
    const float *loop_gate,*reduce,*expand;
    const float *thresholds,*exit_scores,*step[4],*gain[4];
    const float *readout,*cutoff;
    Matrix late,router,down[4],up[4];
    int refinements;
    const uint8_t *tokens;
    const uint16_t *merges;
    int merge_count;
#endif
    Matrix emb;
    const float *pos,*norm;
    Block block[L];
    float *kv;
    float x[D],z[D],qkv[3*D],att[D],ff[F],logits[V],scores[T];
    _Alignas(16) int8_t quant[F];
    const uint8_t *standard; int bank; Block experts[3]; Matrix extraGate; const float *extraScore; void *extraData; Matrix gate; const float *route;
    const uint8_t *journal[4]; int intent105,mode105,depth105[2]; int aspect, skipJournal; int scene, request; int use, tentative, topic, fallback; uint16_t prefix[T];
    int position;
};
static void *alloc_mem(size_t n, int internal) {
    n=(n+15)&~(size_t)15;
#ifdef ESP_PLATFORM
    return heap_caps_aligned_alloc(16,n,(internal?MALLOC_CAP_INTERNAL:MALLOC_CAP_SPIRAM)|MALLOC_CAP_8BIT);
#else
    (void)internal;return aligned_alloc(16,n);
#endif
}
static int32_t dot(const int8_t *a,const int8_t *b,int n) {
#if defined(ESP_PLATFORM) && defined(CONFIG_IDF_TARGET_ESP32S3)
    int32_t out=0;const int8_t *pa=a,*pb=b;int km1=(n>>4)-1;
    __asm__ volatile(
      "ee.zero.accx\n"
      "ee.vld.128.ip q0, %[pa], 16\n"
      "ee.vld.128.ip q1, %[pb], 16\n"
      "loopnez %[km1], 1f\n"
      "ee.vmulas.s8.accx.ld.ip q0, %[pa], 16, q0, q1\n"
      "ee.vld.128.ip q1, %[pb], 16\n"
      "1:\n"
      "ee.vmulas.s8.accx q0, q1\n"
      "ee.srs.accx %[out], %[sh], 0\n"
      : [out] "=&a"(out),[pa] "+&a"(pa),[pb] "+&a"(pb)
      : [km1] "a"(km1),[sh] "a"(0):"memory");
    return out;
#else
    int32_t sum=0;for(int i=0;i<n;i++) sum+=(int32_t)a[i]*b[i];return sum;
#endif
}
int klm_kernel_selftest(void) {
    _Alignas(16) int8_t a[F],b[F];
    for(int i=0;i<F;i++) {a[i]=i%255-127;b[i]=(i*17)%255-127;}
    int sizes[]={16,D,F};
    for(int j=0;j<3;j++) {
        int32_t ref=0;for(int i=0;i<sizes[j];i++)ref+=(int32_t)a[i]*b[i];
        if(dot(a,b,sizes[j])!=ref)return -1;
    }
    return 0;
}
typedef struct {const uint8_t *base;size_t size,offset;int bad;} Reader;
static const void *take(Reader *r,size_t n) {
    size_t off=(r->offset+15)&~(size_t)15;
    if(off>r->size || n>r->size-off) {r->bad=1;return NULL;}
    r->offset=off+n;return r->base+off;
}
static const float *floats(Reader *r,size_t n) {
    const float *p=take(r,n*4);
    if(p)for(size_t i=0;i<n;i++)if(!isfinite(p[i]))r->bad=1;
    return p;
}
static Matrix matrix(Reader *r,int rows,int cols) {
    Matrix m={.w=take(r,(size_t)rows*cols),.scale=floats(r,rows),.rows=rows,.cols=cols};
    if(m.scale)for(int i=0;i<rows;i++)if(m.scale[i]<=0)r->bad=1;
#ifdef KLM_S3_PROJECT
    if (m.w) m.dma_ready = klm_prepare_s3(m.w, (size_t)rows * cols);
#endif
    return m;
}
size_t klm_workspace_bytes(void) {return sizeof(klm)+(size_t)2*L*T*D*4;}
klm *klm_open(const void *blob,size_t bytes) {
    if(!blob || ((uintptr_t)blob&15) || bytes<48)return NULL;
    const uint8_t *b=blob;const uint32_t *h=(const uint32_t*)(b+8);
#ifdef KLM_BPE
    const int recurrent=L==4 && !memcmp(b,"KLMW8v3",8);
    const int deep=L==4 && !memcmp(b,"KLMW8v5",8);
    const int adaptive=deep || (L==4 && !memcmp(b,"KLMW8v4",8));
    if((!recurrent && !adaptive && memcmp(b,"KLMW8v2",8)) || h[8]!=918 || h[9]!=TOKEN_STRIDE)return NULL;
#else
    if(memcmp(b,"KLMW8v1\0",8) || h[8] || h[9])return NULL;
#endif
    if(h[0]!=bytes || h[1]!=L || h[2]!=D || h[3]!=H || h[4]!=F || h[5]!=V || h[6]!=T)return NULL;
    uint32_t hash=2166136261u;for(size_t i=48;i<bytes;i++)hash=(hash^b[i])*16777619u;
    if(hash!=h[7])return NULL;
    klm *m=alloc_mem(sizeof(*m),1);if(!m)return NULL;
    memset(m,0,sizeof(*m));Reader r={.base=b,.size=bytes,.offset=48};
#ifdef KLM_BPE
    m->tokens=take(&r,V*TOKEN_STRIDE);m->merge_count=(int)h[8];m->merges=take(&r,h[8]*6);
    m->chars=m->single_chars;
#else
    m->chars=take(&r,4*V);
#endif
    m->emb=matrix(&r,V,D);m->pos=floats(&r,T*D);
    for(int l=0;l<L;l++) {
        Block *p=&m->block[l];p->n1=floats(&r,D);p->qkv=matrix(&r,3*D,D);p->o=matrix(&r,D,D);
        p->n2=floats(&r,D);p->up=matrix(&r,F,D);p->down=matrix(&r,D,F);
    }
    m->norm=floats(&r,D);
#ifdef KLM_BPE
    if(recurrent) {
        m->loop_gate=floats(&r,D);
        m->reduce=floats(&r,16*D);
        m->expand=floats(&r,D*16);
    } else if(adaptive) {
        if(deep) {
            m->late=matrix(&r,3,D);
            m->readout=floats(&r,3);
            m->cutoff=floats(&r,1);
        }
        m->thresholds=floats(&r,2);
        m->router=matrix(&r,24,D);
        m->exit_scores=floats(&r,2*24);
        static const int widths[4]={16,56,16,12};
        for(int i=0;i<(deep?4:2);i++) {
            const int rank=deep?widths[i]:56;
            m->step[i]=floats(&r,D);
            m->gain[i]=floats(&r,D);
            m->down[i]=matrix(&r,rank,D);
            m->up[i]=matrix(&r,D,rank);
        }
    }
#endif
    if(r.bad || r.offset!=bytes) {klm_close(m);return NULL;}
#ifdef KLM_BPE
    /* Constrain token bytes to the same kana/digit alphabet as v1. */
    for(int i=0;i<V;i++) {
        const uint8_t *row=m->tokens+i*TOKEN_STRIDE;int len=row[0],at=1,count=0;uint32_t single=0;
        if(len>36 || (i<5?len!=0:len==0)) {klm_close(m);return NULL;}
        while(at<=len) {
            uint32_t cp=row[at++];
            if(cp>=0xe0 && cp<=0xef && at+1<=len && (row[at]&0xc0)==0x80 && (row[at+1]&0xc0)==0x80) {
                cp=((cp&15)<<12)|((row[at]&63)<<6)|(row[at+1]&63);at+=2;
                if(cp<0x800) {klm_close(m);return NULL;}
            } else if(cp>=128) {klm_close(m);return NULL;}
            if(!((cp>=0x3041 && cp<=0x3096) || cp==0x30fc || cp==0x3002 || cp==0x3001 || cp==0xff01 || cp==0xff1f || (cp>='0' && cp<='9'))) {klm_close(m);return NULL;}
            single=cp;count++;
        }
        for(int j=len+1;j<TOKEN_STRIDE;j++)if(row[j]) {klm_close(m);return NULL;}
        if(count>12) {klm_close(m);return NULL;}
        if(count==1)m->single_chars[i]=single;
        if(i>=5 && i<106 && count!=1) {klm_close(m);return NULL;}
        if(i>=106 && count<2) {klm_close(m);return NULL;}
        if(i>=5 && i<106)for(int j=5;j<i;j++)if(m->single_chars[j]==single) {klm_close(m);return NULL;}
    }
    for(int i=0;i<m->merge_count;i++) {
        int left=m->merges[3*i],right=m->merges[3*i+1],out=m->merges[3*i+2];
        if(out!=106+i || left<5 || right<5 || left>=out || right>=out) {klm_close(m);return NULL;}
        const uint8_t *a=m->tokens+left*TOKEN_STRIDE,*c=m->tokens+right*TOKEN_STRIDE,*o=m->tokens+out*TOKEN_STRIDE;
        if(a[0]+c[0]!=o[0] || memcmp(o+1,a+1,a[0]) || memcmp(o+1+a[0],c+1,c[0])) {klm_close(m);return NULL;}
    }
#else
    /* Validate the fixed vocabulary, not arbitrary code points from flash. */
    for(int i=0;i<5;i++)if(m->chars[i]) {klm_close(m);return NULL;}
    for(int i=5;i<91;i++)if(m->chars[i]!=(uint32_t)(0x3041+i-5)) {klm_close(m);return NULL;}
    const uint32_t tail[]={0x30fc,0x3002,0x3001,0xff01,0xff1f,'0','1','2','3','4','5','6','7','8','9'};
    for(int i=91;i<V;i++)if(m->chars[i]!=(i<106?tail[i-91]:0)) {klm_close(m);return NULL;}
#endif
    m->kv=alloc_mem((size_t)2*L*T*D*4,0);
    if(!m->kv) {klm_close(m);return NULL;}
    return m;
}
void klm_close(klm *m) {if(m) {free(m->extraData);free(m->kv);free(m);}}
void klm_reset(klm *m) {if(m){m->position=0;m->use=0;m->tentative=0;m->topic=0;m->scene=m->request=m->intent105=0;}}
int klm_rewind(klm *m, int prefix) {
    if (!m || prefix < 0 || prefix > m->position) return 0;
    m->position = prefix; m->use=0;m->tentative=0;m->topic=0;m->scene=m->request=m->intent105=0;
    return 1;
}
static void norm(float *out,const float *in,const float *w) {
    float square=0;for(int i=0;i<D;i++)square+=in[i]*in[i];
    float gain=1/sqrtf(square/D+1e-5f);
    for(int i=0;i<D;i++)out[i]=in[i]*gain*w[i];
}
static float pack_row(int8_t *dst,const float *in,const Matrix *w) {
    float peak=1e-8f;for(int i=0;i<w->cols;i++)if(fabsf(in[i])>peak)peak=fabsf(in[i]);
    float inv=127/peak,scale=peak/127;
#ifdef KLM_S3_PROJECT
    // The activation peak bounds every rounded result to [-127,127].
    // Use the same round-to-nearest instruction as the S3 voice kernel.
    if (!((uintptr_t)in & 15) && !(w->cols & 3)) {
        chibi_pack8(in, dst, w->cols / 4, &inv);
        return scale;
    }
#endif
    for(int i=0;i<w->cols;i++) {
        int q=(int)lrintf(in[i]*inv);if(q>127)q=127;if(q< -127)q=-127;dst[i]=(int8_t)q;
    }
    return scale;
}
static void linear(klm *m,float *out,const float *in,const Matrix *w) {
    float scale=pack_row(m->quant,in,w);
#ifdef KLM_S3_PROJECT
    if (w->dma_ready && klm_project_s3(w->w, w->scale, w->rows, w->cols,
                                       m->quant, F, &scale, 1, out)) return;
#endif
    for(int o=0;o<w->rows;o++)out[o]=(float)dot(w->w+(size_t)o*w->cols,m->quant,w->cols)*scale*w->scale[o];
}
// All parameters live in a read-only flash mapping. The base model and KV stay intact.
int klm_attach(klm *m,const void *blob,size_t bytes) {
    if(!m || !blob || ((uintptr_t)blob&63) || bytes!=KLM_EXT_BYTES || m->route) return 0;
    const uint32_t *h=blob;
    const uint8_t *raw=blob;
    if(memcmp(raw,"K151EX1",8) || h[2]!=bytes || h[3]!=0x65fe24d2u) return 0;
    uint32_t hash=2166136261u;
    for(size_t i=64;i<bytes;i++) hash=(hash^raw[i])*16777619u;
    if(hash!=h[4])return 0;
    Reader r={.base=raw,.size=bytes,.offset=64};
    m->gate=matrix(&r,512,D);
    const float *route=floats(&r,2*512);
    for(int i=0;i<2;i++) {
        Block *b=&m->experts[i];
        *b=m->block[3];
        b->o=matrix(&r,D,D);
        b->up=matrix(&r,F,D);
        b->down=matrix(&r,D,F);
    }
    if(r.bad || r.offset!=bytes)return 0;
    m->route=route;
    return 1;
}
// Four-bit storage, expanded once. No dequantization in the token loop.
int klm_add_third(klm *m,const void *blob,size_t bytes) {
    if(!m || !m->route || m->extraData || !blob || ((uintptr_t)blob&15) || bytes!=KLM_THIRD_BYTES)return 0;
    const uint32_t *h=blob;
    const uint8_t *src=blob;
    if(memcmp(src,"K151EX3",8) || h[2]!=bytes || h[3]!=0x65fe24d2u)return 0;
    uint32_t hash=2166136261u;
    for(size_t i=64;i<bytes;i++) hash=(hash^src[i])*16777619u;
    if(hash!=h[4])return 0;
    uint8_t *buf=alloc_mem(KLM_THIRD_RAM,0);
    if(!buf)return 0;
    const int rows[]={D,F,D},cols[]={D,D,F};
    const size_t meta=96*(D+8);
    size_t in=64+meta,out=meta;
    memcpy(buf,src+64,meta);
    for(int l=0;l<3;l++) {
        const size_t n=rows[l]*cols[l],scales=rows[l]*4;
        if(in+n/2+scales>bytes || out+n+scales>KLM_THIRD_RAM) {free(buf);return 0;}
        for(size_t j=0;j<n/2;j++){
            unsigned v=src[in++];
            buf[out++]=((v&15)^8)-8;
            buf[out++]=((v>>4)^8)-8;
        }
        memcpy(buf+out,src+in,scales);
        out+=scales;in+=scales;
    }
    Reader r={.base=buf,.size=out,.offset=0};
    Matrix gate=matrix(&r,96,D);
    const float *score=floats(&r,96);
    Block b=m->block[3];
    b.o=matrix(&r,D,D);
    b.up=matrix(&r,F,D);
    b.down=matrix(&r,D,F);
    if(r.bad || r.offset!=out || out!=KLM_THIRD_RAM || in!=bytes){free(buf);return 0;}
    m->experts[2]=b;
    m->extraGate=gate;
    m->extraScore=score;
    m->extraData=buf;
    m->standard=src+64+meta;
    return 1;
}
// Retain only a flash pointer to the old bank. QKV, scales and the
// expanded weight buffers are shared. Never allocate in the decoder loop.
#include "context96.inc"
#include "follow.inc"
_Static_assert(sizeof(followWeights)==3*(D*D/2+D*4),"follow-up bank shape");
enum { gateBytes=96*(D+8), bankBytes=KLM_THIRD_BYTES-64-gateBytes };
_Static_assert(sizeof(context96)==bankBytes,"unexpected bank shape");
static const uint32_t hyp102[]={377245448u,636278027u,642676822u,671925925u,1145097756u,1480773377u,4176720460u};
static const uint32_t miss102[]={13564202u,215238987u,426042779u,493153255u,587706243u,730538085u,885587181u,1254015871u,1337903966u,1405014442u,1511188167u,1545833017u,1638377759u,1833838812u,1950349274u,2411002266u,2570627953u,2692019168u,2795206286u,2845539143u,3032078697u,3120688317u,3271669090u,3376388703u,3498721189u,3556497581u,3720705951u,3845019524u,4007985972u,4031367855u,4148088020u,4179972337u,4247082813u,4259123470u,4281441489u};
static const uint32_t hold102[]={68785118u,149142533u,239295342u,410516942u,530735141u,572282988u,832367627u,1088680112u,1320200271u,1340344397u,1439446483u,1478105114u,1700502579u,1786659091u,1840724046u,1920152937u,2012092402u,2128946331u,2159803675u,2377137011u,2495225494u,2560139140u,2624098237u,2731089871u,2835147001u,3200556802u,3326666075u,3551571220u,3615671927u,3702705745u,3711925655u,3767197580u,3807799206u,3925315435u,3995791060u,4097666994u};
static const uint32_t plan102[]={51759239u,70012179u,91827782u,152398562u,259773974u,632589511u,871187160u,972175797u,1241983380u,1352366239u,1413732880u,1592583784u,1616834670u,1771919685u,1876143859u,2087328760u,2406571631u,2524330703u,2636498303u,2854483622u,3057535403u,3471786802u,3657187182u};
static const uint32_t done102[]={2290304u,464021076u,496713124u,503625254u,673720286u,751948490u,838319019u,841570423u,1011175208u,1019299828u,1566406493u,2040787803u,2865275663u,3111598205u,3675713260u,3728653528u,3899010013u,3945289684u,3986969778u,4128708973u,4234046992u};
static int has102(const uint32_t *a,int n,uint32_t k){
 int l=0,r=n;while(l<r){int m=(l+r)/2;if(a[m]<k)l=m+1;else r=m;}return l<n && a[l]==k;
}
#define HIT102(a) has102(a,sizeof(a)/4,key)
// Two optional 4-bit last-block experts. Only one is expanded into the
// existing activation-independent bank. Flash holds no precomputed replies.
enum { journalMatrix=234496, journalMax=327680 };
static int valid102(const uint8_t *data,size_t len,uint32_t type) {
    if(!data || ((uintptr_t)data&15) || len<16+journalMatrix+4 || len>journalMax)return 0;
    const uint32_t *h=(const uint32_t *)data;
    return h[0]==0x3230314bu && h[1]==len && h[3]==type;
}
int klm_journal(klm *m,const void *a,size_t n,const void *b,size_t o){
    if(!m || !m->extraData || !valid102(a,n,'a') || !valid102(b,o,'b'))return 0;
    const uint8_t *d=(const uint8_t*)a+16+journalMatrix;
    uint32_t rows=*(const uint32_t*)d;
    if(!rows || rows>(n-16-journalMatrix-4)/8 || o<16+journalMatrix+8192*4)return 0;
    m->journal[0]=(const uint8_t*)a+16;
    m->journal[1]=(const uint8_t*)b+16;
    return 1;
}
typedef struct { uint32_t hash; uint8_t id,weight; uint16_t pad; } Hint102;
static const Hint102 roots102[]={{51263720u,54,0,0},{55484917u,10,0,0},{63320002u,15,0,0},{69895044u,34,0,0},{77666675u,27,0,0},{83727736u,37,0,0},{128364808u,56,0,0},{150841025u,13,0,0},{152328558u,47,0,0},{161920046u,56,0,0},{184187947u,40,0,0},{190483399u,5,0,0},{207355009u,26,0,0},{227237795u,20,0,0},{229030522u,56,0,0},{232003923u,2,0,0},{240681279u,34,0,0},{254320104u,51,0,0},{266172356u,23,0,0},{386315887u,27,0,0},{400699781u,17,0,0},{552996671u,20,0,0},{588816439u,3,0,0},{615011470u,47,0,0},{616163100u,44,0,0},{616377286u,2,0,0},{617149476u,26,0,0},{637996839u,57,0,0},{653914230u,19,0,0},{689629958u,38,0,0},{697558173u,50,0,0},{709468873u,34,0,0},{721813617u,29,0,0},{740104317u,55,0,0},{757134699u,52,0,0},{764938201u,11,0,0},{767452459u,29,0,0},{790119535u,48,0,0},{796750358u,40,0,0},{816476196u,12,0,0},{835895171u,45,0,0},{836918205u,61,0,0},{844073821u,7,0,0},{850600091u,11,0,0},{874737532u,36,0,0},{889018748u,52,0,0},{904028351u,17,0,0},{979599351u,39,0,0},{995230161u,48,0,0},{1124298061u,60,0,0},{1133573671u,22,0,0},{1154859715u,3,0,0},{1170087795u,1,0,0},{1199065875u,41,0,0},{1213258165u,39,0,0},{1238990986u,4,0,0},{1240614954u,30,0,0},{1263570667u,22,0,0},{1297524125u,28,0,0},{1299983706u,16,0,0},{1301415042u,36,0,0},{1341171133u,13,0,0},{1369048867u,1,0,0},{1381705635u,63,0,0},{1439084760u,15,0,0},{1446663967u,57,0,0},{1475073395u,35,0,0},{1482932841u,46,0,0},{1507588166u,28,0,0},{1584579093u,11,0,0},{1587563754u,33,0,0},{1598130306u,30,0,0},{1691270637u,43,0,0},{1749425036u,41,0,0},{1760958535u,12,0,0},{1819483327u,24,0,0},{1823624606u,17,0,0},{1854855375u,12,0,0},{1922547865u,26,0,0},{1982742705u,42,0,0},{2006492627u,25,0,0},{2028233981u,18,0,0},{2134114780u,58,0,0},{2136584598u,17,0,0},{2137581014u,64,0,0},{2179049441u,50,0,0},{2179074697u,8,0,0},{2356973703u,28,0,0},{2360335793u,10,0,0},{2402771903u,20,0,0},{2406586763u,6,0,0},{2443704337u,45,0,0},{2487932373u,19,0,0},{2492150308u,27,0,0},{2498580806u,56,0,0},{2568904521u,19,0,0},{2569638292u,46,0,0},{2609213730u,25,0,0},{2629588398u,2,0,0},{2673931105u,10,0,0},{2685903678u,16,0,0},{2693849964u,9,0,0},{2735091876u,1,0,0},{2813976641u,42,0,0},{2827674427u,38,0,0},{2893757723u,1,0,0},{2916671187u,24,0,0},{2936828793u,59,0,0},{3019586504u,33,0,0},{3031114817u,35,0,0},{3035376163u,49,0,0},{3070070035u,12,0,0},{3084276105u,60,0,0},{3119262988u,43,0,0},{3203275020u,19,0,0},{3208961383u,14,0,0},{3247491118u,35,0,0},{3276412543u,11,0,0},{3286166068u,17,0,0},{3289247470u,21,0,0},{3320841130u,6,0,0},{3344775270u,28,0,0},{3400196008u,18,0,0},{3423947496u,57,0,0},{3454384456u,53,0,0},{3464047226u,24,0,0},{3525128913u,24,0,0},{3538845349u,46,0,0},{3543890209u,61,0,0},{3547830152u,47,0,0},{3561264658u,44,0,0},{3571646467u,52,0,0},{3592634779u,60,0,0},{3593158447u,16,0,0},{3605315280u,40,0,0},{3634418682u,10,0,0},{3679443466u,44,0,0},{3686587078u,48,0,0},{3735911278u,40,0,0},{3819651377u,54,0,0},{3837145242u,60,0,0},{3885246742u,7,0,0},{3914621167u,23,0,0},{3938251363u,48,0,0},{3939450303u,34,0,0},{3968543664u,20,0,0},{3975061857u,16,0,0},{3993328754u,10,0,0},{4015084349u,50,0,0},{4039391916u,53,0,0},{4040381000u,61,0,0},{4060050358u,21,0,0},{4062887352u,62,0,0},{4074719896u,36,0,0},{4086188899u,62,0,0},{4111951814u,62,0,0},{4124638286u,4,0,0},{4133560949u,62,0,0},{4170862517u,55,0,0},{4178307390u,26,0,0},{4209836453u,1,0,0},{4258914764u,27,0,0},{4284119267u,5,0,0}};
static int classify102(klm*m,int p,int *mode){
    if(!m->journal[0])return 0;
    const uint32_t *idx=(const uint32_t*)(m->journal[0]+journalMatrix);
    const Hint102 *keys=(const Hint102*)(idx+1);
    const int8_t *aux=(const int8_t*)(m->journal[1]+journalMatrix);
    uint8_t t[96];int n=0;
    for(int j=0;j<p;j++){
        int id=m->prefix[j];if(id<5)continue;
        const uint8_t *u=m->tokens+(size_t)id*TOKEN_STRIDE;
        for(int k=1;k<=u[0];){
            unsigned a=u[k++];
            if(a<0xe0 || a>0xef || k+1>u[0] || n>=96)return 0;
            unsigned v=((u[k]&3)<<6)|(u[k+1]&63);k+=2;
            t[n++]=v==0x6f?0x8f:v==0x92?0x4a:v;
        }
    }
    int hyp=0,miss=0,hold=0,plan=0,done=0;
    int anchor[65]={0};
    int vote[65]={0},state[4]={0},best=0,second=0;
    for(int j=0;j<n;j++){
        uint32_t key=2166136261u;
        for(int z=0;z<7 && j+z<n;z++){
            key=(key^t[j+z])*16777619u;
            if(!z)continue;
            int u=0,v=sizeof(roots102)/sizeof(*roots102);
            while(u<v){int mid=(u+v)/2;if(roots102[mid].hash<key)u=mid+1;else v=mid;}
            if(u<sizeof(roots102)/sizeof(*roots102) && roots102[u].hash==key)
                anchor[roots102[u].id]=j+1;
            if(HIT102(hyp102))hyp=j+1;
            if(HIT102(miss102))miss=j+1;
            if(HIT102(hold102))hold=j+1;
            if(HIT102(plan102))plan=j+1;
            if(HIT102(done102))done=j+1;
            if(z<=3)for(int r=0;r<4;r++)state[r]+=aux[4*(key&8191)+r];
            int lo=0,hi=(int)*idx;
            while(lo<hi){int mid=(lo+hi)/2;if(keys[mid].hash<key)lo=mid+1;else hi=mid;}
            if(lo<(int)*idx && keys[lo].hash==key && keys[lo].id<=64)vote[keys[lo].id]+=keys[lo].weight;
        }
    }
    for(int i=1;i<=64;i++){
        if(!anchor[i])continue;
        if(i<=32 && miss)vote[i]+=12;
        if((i==55 || i==48 || i==62) && hyp>anchor[i])vote[i]+=18;
        if(vote[i]>vote[best]){second=best;best=i;}
        else if(vote[i]>vote[second])second=i;
    }
    int s=1,r=0;
    for(int i=2;i<4;i++)if(state[i]>state[s])s=i;
    for(int i=1;i<4;i++)if(i!=s && state[i]>state[r])r=i;
#ifdef TRACE102
    fprintf(stderr,"%d %d %d %d %d %d %d\n",best,vote[best],vote[second],s,state[s],state[r],n);
#endif
    if(!best || vote[best]<2*vote[second])return 0;
    if(best>32){
        if(hyp<=anchor[best] || (vote[best]<20 && best!=55 && best!=48 && best!=62))return 0;
        *mode=1;
    }else{
        if(best==24 && miss && !done && !plan && state[3]<state[0])return 0;
        if(hold || (hyp && !miss) || (!miss&&!done&&!plan))return 0;
        if(miss && (miss>=done-1 || state[3]>state[1]))s=3;
        else if(plan>done)s=2;
        else if(done && (state[1]>state[0]+24 || state[1]>32))s=1;
        else if(state[s]-state[r]<48 || state[s]<55)return 0;
        if(vote[best]<12)return 0;
        *mode=s;
    }
    return best;
}
#undef HIT102

// Optional pair of Q4 heads. Shared K/V, read-only topic classifier.
// A new conversation only remembers a class and its last follow-up type.
int klm_add105(klm *m,const void *c,const void *d){
    if(!m || !m->journal[1] || !c || !d)return 0;
    const uint32_t *a=c,*b=d;
    if(a[0]!=0x3530314b || b[0]!=a[0] || a[1]!=235536 || b[1]!=369024 ||
       a[3]<1 || a[3]>2 || b[3]<1 || b[3]>2)return 0;
    m->journal[2]=(const uint8_t*)c+16;
    m->journal[3]=(const uint8_t*)d+16;
    m->depth105[0]=a[3];m->depth105[1]=b[3];
    return 1;
}
#include "support105.inc"
static int score105(klm *m,const uint8_t *seq,int len,float margin,int needed){
    const int8_t *emb=(const int8_t*)m->journal[3]+journalMatrix+D*4;
    const int8_t *readout=emb+4096*32;
    const float *bias=(const float*)(readout+67*32);
    int32_t agg[32]={0};int count=0;
    for(int j=0;j<len && count<112;j++){
        uint32_t h=2166136261u;
        for(int k=0;k<5 && j+k<len && count<112;k++){
            h=(h^seq[j+k])*16777619u;
            if(!k)continue;
            const int8_t *row=emb+((h^(h>>16))&4095)*32;
            for(int l=0;l<32;l++)agg[l]+=row[l];
            ++count;
        }
    }
    float first=-1.e9f,second=first,scale=bias[67]/sqrtf((float)count);
    int best=0;
    for(int i=0;i<67;i++){
        int score=0;
        for(int j=0;j<32;j++)score+=readout[i*32+j]*agg[j];
        float s=score*scale+bias[i];
        if(s>first){second=first;first=s;best=i;}
        else if(s>second)second=s;
    }
    if(best>64 && len>20)return 0;
    if(first-second<margin || !best)return 0;
    if(best>=65)return best;
    // A collision in the hashed embedding alone cannot start a new topic.
    for(int i=1;i+2<len-1;i++){
        uint32_t tri=((uint32_t)best<<24)|(seq[i+2]<<16)|(seq[i+1]<<8)|seq[i];
        unsigned a=0,b=sizeof(evidence105)/sizeof(*evidence105);
        while(a<b){unsigned mid=(a+b)/2;
            if(evidence105[mid]==tri){if(!--needed)return best;break;}
            if(evidence105[mid]<tri)a=mid+1;else b=mid;
        }
    }
    return 0;
}
#include "kana_conv.h"
static int prior105(klm *m,uint8_t *seq,int len){
    int intent=score105(m,seq,len,2.f,1);
    if(intent || len<10 || len>36)return intent;
    // Retry polite or indirect questions without the request particle.
    static const uint8_t ending[][8]={
        {5,79,140,139,75,106}, // くれるかな
        {4,130,137,72,139}, // もらえる
        {3,79,140,139}, // くれる
        {4,123,87,68,106}, // ほしいな
        {7,99,102,106,147,103,89,75}, // ってなんですか
        {5,99,102,106,66,107}, // ってなあに
        {4,99,102,106,107}, // ってなに
        {6,99,102,105,147,106,110}, // ってどんなの
        {5,106,147,103,89,75}, // なんですか
    };
    for(unsigned i=0;i<sizeof(ending)/sizeof(*ending);++i){
        int end=len-1-ending[i][0];
        if(end<6 || memcmp(seq+end,ending[i]+1,ending[i][0])!=0)continue;
        uint8_t prev=seq[end];
        seq[end]=2;
        int hit=0;
        for(int j=0;j<=end-6 && j<=12;j+=2){
            uint8_t saved=seq[j];
            seq[j]=1;
            int v=score105(m,seq+j,end+1-j,5.f,2);
            seq[j]=saved;
            if(v>=33 && v<=64){
                if(hit && hit!=v)return 0;
                hit=v;
            }
        }
        seq[end]=prev;
        if(hit)return hit;
        break;
    }
    if(len<13)return 0;
    // A long lead-in can drown out the subject. Require two confident
    // suffixes to agree. Never drop the ending (often a negation).
    int topic=0,hits=0;
    for(int skip=2;skip<=len-9 && skip<=14;skip+=2){
        seq[skip]=1;
        int hit=score105(m,seq+skip,len-skip,6.f,3);
        if(hit<=0 || hit>32)continue; // Keep the subject for persona questions.
        if(topic && topic!=hit)return 0;
        topic=hit;
        ++hits;
    }
    return hits>=2?topic:0;
}
int klm_intent105(klm *m,const int *ids,int n,int previous){
    if(!m->journal[3] || n<3)return 0;
    uint8_t seq[96]={1};
    int len=1;
    for(int j=1;j<n-1;j++){
        const uint8_t *u=m->tokens+(size_t)ids[j]*TOKEN_STRIDE;
        for(int k=1;k<=u[0];){
            unsigned a=u[k++];
            if(a<0xe0 || a>0xef || k+1>u[0] || len>=95)return 0;
            unsigned v=((u[k]&3)<<6)|(u[k+1]&63); k+=2;
            if(v==0x02 || v==0x1f)continue;
            seq[len++]=v==0x6f?0x8f:v==0x92?0x4a:v;
        }
    }
    seq[len++]=2;
    // Only a fresh yes/no question can consume a short answer.
    if(previous>0 && previous<99 && asks106[previous] && len<=14){
        uint32_t h=2166136261u;
        for(int i=1;i<len-1;i++)h=(h^seq[i])*16777619u;
        int act=answer106(h);
        if(act)return -act;
    }
    // "A, but B": an explicit second event supersedes the first.
    // Avoid treating a trailing hesitation as the subject.
    static const uint8_t contrast[][6]={
        {2,81,105}, // けど
        {3,96,81,105}, // だけど
        {2,110,107}, // のに
        {3,81,140,105}, // けれど
        {5,96,81,140,105,130}, // だけれども
        {2,103,130}, // でも
    };
    for(int i=len-7;i>=5;i--){
        int j=0;
        for(;j<(int)(sizeof(contrast)/sizeof(*contrast));j++){
            int size=contrast[j][0],end=i+1;
            if(i<size+3 || memcmp(seq+end-size,contrast[j]+1,size))continue;
            uint8_t keep=seq[i];seq[i]=1;
            int tail=classify106(seq+i,len-i,0);
            seq[i]=keep;
            if((tail>=1 && tail<=32) || (tail>=67 && tail<=82))return tail;
        }
    }
    uint8_t scratch[96];
    memcpy(scratch,seq,len);
    int prior=prior105(m,scratch,len);
    return classify106(seq,len,prior);
}
void klm_activate105(klm *m,int intent,int mode){
    m->intent105=intent;m->mode105=mode;
}
int klm_trace105(const klm *m){
    return m->use==3 && m->bank>=5 ? m->intent105+128*m->mode105:0;
}
static void swap_bank(klm *m,int next){
    if(next==m->bank)return;
    const uint8_t *src=next>=3?m->journal[next-3]:next==2?followWeights:(next?context96:m->standard);
    uint8_t *dst=(uint8_t *)m->extraData+gateBytes;
    // The follow-up FFN uses D hidden units, the original two use F.
    // Reset the whole descriptor on every bank switch, including scales.
    const int width=next==2?D:F;
    const int rows[]={D,width,D},cols[]={D,D,width};
    Block *blk=&m->experts[2];
    Matrix *proj[]={&blk->o,&blk->up,&blk->down};
    for(int l=0;l<3;l++){
        Matrix *w=proj[l];
        w->w=(const int8_t *)dst;
        w->rows=rows[l]; w->cols=cols[l];
        unsigned half=rows[l]*cols[l]/2;
        for(unsigned i=0;i<half;i++){
            unsigned v=*src++;
            *dst++=((v&15)^8)-8;
            *dst++=((v>>4)^8)-8;
        }
        size_t bytes=4*rows[l];
        w->scale=(const float *)dst;
        memcpy(dst,src,bytes);
        src+=bytes;dst+=bytes;
#ifdef KLM_S3_PROJECT
        w->dma_ready=klm_prepare_s3(w->w,half*2);
#endif
    }
    m->bank=next;
}
int klm_path(const klm *m){return m->use==3?3+m->bank:m->use;}
// Track one recent scene independently from the original token-prefix memory.
#include "scene.inc"
static int feature97(const uint32_t *a,int n,uint32_t h){
    uint32_t key=(h^(h>>16))<<8;
    int lo=0;
    while(lo<n){
        int mid=lo+(n-lo)/2;
        uint32_t v=a[mid]&0xffffff00u;
        if(v==key)return a[mid]&255;
        if(v<key)lo=mid+1;else n=mid;
    }
    return 0;
}
#define CUE(t,h) feature97(t,sizeof(t)/sizeof(*(t)),(h))
static inline uint32_t mix97(uint32_t h,unsigned v){
    if(v==0x6f)v=0x8f;
    if(v==0x92)v=0x4a;
    return (h^v)*16777619u;
}
static int follow_kind(const uint8_t *a,int n){
    // Only short, complete follow-up questions. Do not apply a scene to
    // unrelated questions containing a similar substring.
    if(n<2 || n>30)return 0;
    unsigned lead=1;
    uint32_t hash=2166136261u;
    for(int i=0;i<n-1 && i<10;i++){
        hash=mix97(hash,a[i]);
        if(CUE(beforeCue,hash))lead|=1u<<(i+1);
    }
    for(int i=0;lead;i++,lead>>=1)if(lead&1){
        uint32_t h=2166136261u;
        for(int j=i;j<n && j<i+16;j++){
            h=mix97(h,a[j]);
            int k=CUE(followUps,h);
            if(!k)continue;
            if(j==n-1)return k;
            uint32_t rest=2166136261u;
            for(int t=j+1;t<n;t++)rest=mix97(rest,a[t]);
            if(CUE(afterCue,rest))return k;
        }
    }
    return 0;
}
static int classify_scene(const uint8_t *a,int n){
    int best=0,weight=0,cut=0;
    for(int i=0;i<n;i++){
        uint32_t h=2166136261u;
        for(int j=i;j<n && j<i+16;j++){
            h=mix97(h,a[j]);
            if(j==i)continue;
            int v=CUE(sceneCues,h);
            if(!v)continue;
            // A contrast marks a new clause. Negation cancels the preceding cue.
            if(v==62 || v==63){
                best=0;weight=0;cut=j+1;
                i=j;
                break;
            }
            int w=j-i+1;
            if(w==2 && j!=n-1)continue;
            if(w>weight || (i>=cut && w>=weight-1)){
                weight=w;best=v;cut=j+1;
            }
        }
    }
    return best;
}
// Only semantic cues enter the model. No generated text is looked up here.
static uint32_t phrase_key(const uint8_t *t,int n){
    uint32_t h=2166136261u;
    for(int j=0;j<n;j++)h=mix97(h,t[j]);
    return h;
}
typedef struct {int act,subject,favorite,like;} Observation;
static Observation parse_cue(const uint8_t *t,int n,int depth){
    Observation o={0};
    if(n<=0 || n>40)return o;
    int d=CUE(speechCues,phrase_key(t,n));
    if(d){o.act=d;return o;}
    // Longest first. Suffixes (including negatives) must match in full.
    for(int k=n>10?10:n;k>=1;k--){
        unsigned h=phrase_key(t,k);
        int value=CUE(favCues,h);
        if(value){
            if(depth<3 && k+2<n){
                for(int j=k+2;j<n && j<=k+5;j++){
                    if(!CUE(compareCues,phrase_key(t+k,j-k)))continue;
                    Observation v=parse_cue(t+j,n-j,depth+1);
                    if(v.favorite && categories[v.favorite-31]==categories[value-31]){
                        if(v.like==3)v.like=1;
                        return v;
                    }
                }
            }
            if(k+2<n && CUE(joinCues,phrase_key(t+k,1))){
                for(int j=k+2;j<n && j<=k+11;j++){
                    int right=CUE(favCues,phrase_key(t+k+1,j-k-1));
                    if(right && CUE(pickCues,phrase_key(t+j,n-j))){
                        if(categories[value-31]==categories[right-31]){
                            const int persona[]={0,33,35,44,51,55,60};
                            int c=categories[value-31];
                            if(value==persona[c] || right==persona[c]){
                                o.act=80+c;
                                return o;
                            }
                        }
                    }
                }
            }
            int like=k==n?3:CUE(likeCues,phrase_key(t+k,n-k));
            if(like){o.favorite=value;o.like=like;return o;}
        }
    }
    if(depth>=3)return o;
    for(int k=n>10?10:n-1;k>=1;k--){
        uint32_t h=phrase_key(t,k);
        int who=CUE(subjectCues,h);
        int cat=CUE(categoryCues,h);
        if(cat || CUE(correctionCues,h)){
            Observation v=parse_cue(t+k,n-k,depth+1);
            if(v.favorite && (!cat || categories[v.favorite-31]==cat)){
                if(v.like==3 && !cat)v.like=4;
                return v;
            }
            if(cat && v.act==90+cat)return v;
        }
        if(who || CUE(leadCues,h)){
            Observation v=parse_cue(t+k,n-k,depth+1);
            if(v.act || v.favorite){if(who)v.subject=who;return v;}
        }
    }
    for(int k=n>8?8:n-1;k>=1;k--){
        if(CUE(tailCues,phrase_key(t+n-k,k))){
            Observation v=parse_cue(t,n-k,depth+1);
            if(v.act || v.favorite)return v;
        }
    }
    return o;
}
enum {D_PERSON=63,D_SOCIAL=62};
static int answer_as(int *kind,int scene,int task){
    *kind=task;
    return scene;
}
static int alternate(int last){return last<=2?3-last:(last<=6?last+4:last-4);}
static int dialogue_step(KlmConversation *s,const uint8_t *text,int count,int *kind,int64_t now){
    int prior=s->topic,last=s->proposal,voice=s->voice;
    s->voice=0;
    Observation o=parse_cue(text,count,0);
    int act=o.act;
    if(act==D_FORGET){
        *s=(KlmConversation){0};
        return answer_as(kind,D_SOCIAL,5);
    }
    // A completed topic must not leak into a new exchange.
    int beat=s->beat;
    s->beat=0;
    if(act>=D_SUCCESS && act<=D_HUG){
        s->proposal=0;
        s->topic=act==D_SUCCESS||act==D_PASS?12:act==D_HUG?0:11;
        s->beat=25+act-D_SUCCESS;
        return answer_as(kind,D_SOCIAL,s->beat);
    }
    if(beat>=25 && beat<=29 && (act==D_THANKS || act==D_YES)){
        return answer_as(kind,D_SOCIAL,(beat==25||beat==28)?44:45);
    }
    if(beat==18 && (act==D_REALLY || act==D_WHY)){
        return answer_as(kind,D_SOCIAL,50);
    }
    if(act==D_UNHAPPY || act==D_CHECKIN){
        s->proposal=0;s->topic=act==D_UNHAPPY?11:0;
        return answer_as(kind,D_SOCIAL,act==D_UNHAPPY?57:58);
    }
    if(act==D_CHAT){
        s->proposal=s->topic=0;
        return answer_as(kind,D_SOCIAL,52);
    }
    if(act==D_MOVIE || ((beat==13 || beat==15) && (act==D_WHY || act==D_NO || act==D_ANOTHER))){
        int follow=beat==13||beat==15;
        int task=!follow?13:act==D_WHY?beat+1:beat+2;
        s->beat=task==17?0:(task<=14?13:15);
        s->proposal=0;s->topic=0;
        return answer_as(kind,D_PERSON,task);
    }
    int story=(beat>=33 && beat<=40);
    if(act==D_STORY || (story && (act==D_ANOTHER || act==D_NO))){
        s->proposal=s->topic=0;
        s->beat=!story?33:beat<=36?37:beat<=38?39:31;
        return answer_as(kind,D_SOCIAL,s->beat);
    }
    if(story){
        int next=0;
        if(beat==33 && (act==D_SQUARE || act==D_ROUND))next=act==D_SQUARE?34:35;
        else if(beat==37 && ((o.favorite && o.like==3) || act==D_YES))next=38;
        else if(act==D_WHY || act==D_MORE || act==D_DUNNO || act==D_YES)
            next=beat==33?36:beat==37?38:beat==39?40:31;
        if(next){
            s->beat=next;
            return answer_as(kind,D_SOCIAL,next);
        }
    }
    if((beat==1 || beat==55 || beat==56) && (act==D_ANOTHER || act==D_DUNNO || act==D_NO)){
        return answer_as(kind,D_SOCIAL,beat==1?51:beat);
    }

    if(o.favorite && o.subject==2 && o.like==1)act=80+categories[o.favorite-31];
    if(o.favorite && o.subject!=2){
        int f=o.favorite,c=categories[f-31];
        int within=c==1?prior==30:c==2?(prior==22 || prior==23):0;
        if(o.like==4 && s->favorites[c])o.like=1;
        if(o.like==1 || (o.like==3 && within)){
            s->topic=0;s->proposal=0;s->focus=c;
            if(o.like==1){
                s->favorites[c]=f;
                s->since[c]=now;
            }
            return answer_as(kind,f,1);
        }
        if(o.like==2){
            s->proposal=s->topic=0;
            if(s->favorites[c]==f)s->favorites[c]=0;
            return answer_as(kind,D_SOCIAL,53);
        }
    }
    if(act>=80 || act==D_RECALL || act==D_SELF || act==D_GENERAL){
        s->proposal=0;
        int cat=act>=80?act%10:act==D_RECALL?s->focus:prior==30?1:s->focus;
        int recall=act>=90 || act==D_RECALL || o.subject==1;
        if(recall){
            int f=s->favorites[cat];
            return f ? answer_as(kind,f,2) : answer_as(kind,D_SOCIAL,6);
        }
        if(cat && (act>=80 || act==D_SELF || o.subject==2)){
            s->voice=cat;
            return answer_as(kind,D_PERSON,cat);
        }
        s->voice=7;
        return answer_as(kind,D_SOCIAL,12);
    }
    if(act==D_WHY && voice){
        return voice==7 ? answer_as(kind,D_SOCIAL,13) : answer_as(kind,D_PERSON,voice+6);
    }
    if(act==D_WHY && last){
        return last<=2?answer_as(kind,prior,last+12):answer_as(kind,D_SOCIAL,9);
    }
    if(act==D_YES && last){
        s->proposal=0;
        return last<=2?answer_as(kind,prior,last+10):answer_as(kind,D_SOCIAL,last==3||last==7?10:8);
    }
    if(act==D_INDOOR){
        s->proposal=0;s->topic=27;
        return answer_as(kind,D_SOCIAL,24);
    }
    if((act==D_NEITHER || act==D_NO) && last){
        if(act==D_NO && last!=2 && last<=6){
            s->proposal=alternate(last);
            return answer_as(kind,prior,s->proposal);
        }
        s->proposal=0;s->beat=last==4||last==8?55:last==5||last==9?56:1;
        return answer_as(kind,D_SOCIAL,1);
    }
    if(act==D_CHEER){
        s->proposal=0;
        return answer_as(kind,D_SOCIAL,prior==16||prior==29?15:prior==26?16:17);
    }
    int task=act==D_QUIET?3:act==D_LISTEN?4:act==D_STAY?2:act==D_CLOSE?11:
             act==D_PRAISE?18:act==D_TOGETHER?19:act==D_MOOD?23:act==D_SWITCH?14:0;
    if(task){
        if(act==D_PRAISE)s->beat=18;
        s->proposal=s->topic=0;
        if(act==D_SWITCH)s->focus=0;
        return answer_as(kind,D_SOCIAL,task);
    }
    int ask=0;
    if(prior)ask=follow_kind(text,count);
    else if(count<=16 && (ask=CUE(standalone,phrase_key(text,count))))prior=27;
    if(ask && (ask!=2 || last)){
        if(ask==2 && (last==2 || last>6)){
            s->proposal=0;s->beat=last==4||last==8?55:last==5||last==9?56:1;
            return answer_as(kind,D_SOCIAL,1);
        }
        if(ask==2 || ask==last)ask=alternate(last);
        s->proposal=ask;s->topic=prior;
        return answer_as(kind,prior,ask);
    }
    if(act==D_ANOTHER || act==D_MORE){
        s->proposal=s->topic=0;
        return answer_as(kind,D_SOCIAL,59);
    }
    int topic=classify_scene(text,count);
    if(topic==17 && (prior==16 || prior==26))topic=prior;
    s->topic=topic;
    s->proposal=0;
    return 0;
}
int klm_scene(klm *m,const int *ids,int n,KlmConversation *s,int *kind,int64_t now){
    *kind=0;
    if(!m->standard)return 0;
    for(int c=1;c<=6;c++){
        if(now<s->since[c] || now-s->since[c]>=60000000)s->favorites[c]=0;
    }
    uint8_t text[96];int count=0;
    for(int j=1;j<n-1;j++){
        if(ids[j]<5 || ids[j]>=V)goto other;
        const uint8_t *p=m->tokens+(size_t)ids[j]*TOKEN_STRIDE;
        for(int k=1;k<=p[0];){
            unsigned v=p[k++];
            if(v>=0xe0 && v<=0xef && k+1<=p[0]){
                v=((p[k]&3)<<6)|(p[k+1]&63);k+=2;
            }else goto other;
            if(count==sizeof(text))goto other;
            text[count++]=v;
        }
    }
    return dialogue_step(s,text,count,kind,now);
other:
    s->beat=s->voice=s->proposal=s->topic=0;
    return 0;
}

void klm_context(klm *m,int scene,int request){
    m->scene=scene;
    m->request=request;
}

#include "kana_evidence.inc"
#include "focus.inc"
#include "intent96.inc"
#include "outside96.inc"
static inline int find_span(unsigned key,const uint8_t *data,const uint16_t *first) {
    unsigned bucket=key>>13;
    int lo=first[bucket],hi=first[bucket+1];
    key&=8191;
    while(lo<hi){
        int mid=(lo+hi)/2;
        const uint8_t *v=data+3*mid;
        unsigned row=v[0]|(unsigned)v[1]<<8|(unsigned)v[2]<<16;
        if((row>>11)==key)return row&2047;
        if((row>>11)<key)lo=mid+1;else hi=mid;
    }
    return 0;
}
// Recover short character spans across tokenizer boundaries. The learned
// topic score can request one more pass over only the last projection.
static int supported(klm *m,int p,float score) {
    int votes[128]={0}, length=0;
    uint64_t hist=0;
    int exclude=0,anchor=0;
    uint16_t change[128]={0}, categories[61]={0};
    int left=0,right=0,pivot=0,front=0,question=0,sky=0,phase=0,except=0,neg=0,meal=0,deny=0;
    unsigned context=0;
    for(int j=0;j<p;j++){
        int id=m->prefix[j];
        if(id<5)continue;
        const uint8_t *t=m->tokens+(size_t)id*TOKEN_STRIDE;
        for(int k=1;k<=t[0];){
            unsigned v=t[k++];
            if(v>=0xe0 && v<=0xef && k+1<=t[0]){
                v=((t[k]&3)<<6)|(t[k+1]&63);k+=2;
            }
            if(v==0x6f)v=0x8f;
            else if(v==0x92)v=0x4a;
            else if(v==0xfc)v=0x46;
            hist=(hist<<8)+v;
            length++;
            for(int n=2;n<=7 && n<=length;n++){
                uint64_t gram=hist & (UINT64_MAX >> (64-8*n));
                unsigned key=(unsigned)gram ^ ((unsigned)n<<24) ^ ((unsigned)(gram>>32)*0x78b19u);
                key*=2654435761u;
                key=((key^(key>>16))*0x7feb352du)>>(32-21);
                int z=find_span(key,evidence,evidenceFirst);
                if(z)votes[z>>4]+=z&15;
                if(n>=3){
                    int guard=find_span(key,outside,outsideFirst);
                    if(guard==1)exclude=1;
                    else if(guard)anchor=guard>>4;
                    int vote=find_span(key,intent,intentFirst);
                    if(vote)categories[vote>>4]+=vote&15;
                }
                int row=find_span(key,focus,focusFirst);
                if(!row)continue;
                int c=row>>4;
                if(row&15)change[c]+=row&15;
                else if(c==1 || c==2)pivot=1;
                else if(c==3 && !pivot)front=1;
                else if(c==4)question=1;
                else if(c==5 || c==6)sky=c;
                else if(c==7 || c==8)phase=c;
                else if(c==9)except=1;
                else if(c==10)neg=1;
                else if(c==11)question=1;
                else if(c==12)meal=1;
                else if(c==13)deny=1;
                else if(c==14 && !left)question=0;
                else if(c>=15 && c<=20)context|=1u<<(c-15);
                else if(c>=100){if(pivot || front)right=c;else left=c;}
            }
        }
    }
    // Comparative pivot and preference marker locate the preferred noun.
    // No prediction is forced: uncertain candidates fall back to the old block.
    int first=0,runner=0,selected=0;
    for(int i=1;i<=60;i++){
        int n=categories[i];
        if(n>first){runner=first;first=n;selected=i;}
        else if(n>runner)runner=n;
    }
    if(!exclude && anchor && !(left && right && pivot && anchor!=41)){
        m->topic=anchor;
        return 3;
    }
    if(!exclude && !(selected==35 && length<=9) && !pivot && first>=60 && first>=length*3 && first>=runner+40 && first>=runner*3/2){
        m->topic=selected;
        return 3;
    }
    if(deny)return 0;
    if(!question && pivot && left && right && left!=right){
        m->topic=1+(front?left:right);
        return 2;
    }
    if(sky && phase && !except && (phase==7 || sky==5)){
        m->topic=1+(phase==8?117:(sky==5?3:122));
        return 2;
    }
    // Recognize separated subject and predicate after intervening adverbs.
    if(context && !(context&32) && !neg){
        if((context&3)==3)m->topic=120;
        else if((context&12)==12)m->topic=127;
        else if(context&16)m->topic=6;
        if(m->topic)return 2;
    }
    int best=0,second=0,cls=0;
    for(int i=0;i<127;i++){
        int val=change[i];
        if(val>best){second=best;best=val;cls=i;}
        else if(val>second)second=val;
    }
    if((cls!=123 || meal) && !except && (!neg || cls==54) && best>=24 && best-second>=14){
        m->topic=cls+1;
        return 2;
    }
    int a=0,b=0,winner=0;
    for(int j=0;j<109;j++){
        int n=votes[j];
        if(n>a){b=a;a=n;winner=j+1;}else if(n>b)b=n;
    }
    int dominant = (a-b)*2 >= a && a>votes[109];
    if(dominant && a>=24 && a>=length*2)m->topic=winner;
    return dominant && ((a>=26 && a>=2*length && score>=-7.f) ||
                         (a>=49 && a>=3*length && score>=-15.f) || (winner>=102 && winner<=104 && a>=42 && a>=3*length && score>=-23.f));
}
static void route_expert(klm *m,const float *x,int p){
    m->tentative=0;
    m->topic=0;
    m->fallback=0;
    m->use=0;
    if(!m->route || p<=1)return;
    if(m->intent105 && !m->skipJournal && m->journal[3]){
        int key=m->intent105;
        m->use=3;
        m->topic=key<65?(key-1)%32+1:33+(key-67)%16;
        m->aspect=m->mode105;
        swap_bank(m,5+(key<65?key>32:key>=83));
        return;
    }
    if(m->scene && m->request && m->extraData){
        m->use=3;
        m->topic=m->scene;
        swap_bank(m,2);
        return;
    }
    float sx=1e-12f,se=1e-12f;
    memset(m->z,0,sizeof(m->z));
    for(int j=0;j<p;j++){
        int id=m->prefix[j];
        if(id==0)return; // Keep short-memory turns on the original network.
        for(int i=0;i<D;i++)m->z[i]+=m->emb.w[id*D+i]*m->emb.scale[id];
    }
    for(int i=0;i<D;i++){sx+=x[i]*x[i];se+=m->z[i]*m->z[i];}
    int mode=0,category=m->skipJournal?0:classify102(m,p,&mode);
    if(category){
        m->use=3;
        m->topic=category>32?category-32:category;
        m->aspect=mode;m->tentative=1;
        swap_bank(m,3+(category>32));
        return;
    }
    sx=16.f/sqrtf(sx); se=48.f/sqrtf(se);
    for(int i=0;i<D;i++)m->z[i]=m->z[i]*se+x[i]*sx;
    linear(m,m->ff,m->z,&m->gate);
    float y[2]={0,0};
    for(int i=0;i<512;i++)if(m->ff[i]>0){
        y[0]+=m->ff[i]*m->route[i];
        y[1]+=m->ff[i]*m->route[i+512];
    }
#ifdef KLM_TEST_GATE
    fprintf(stderr,"%f\t%f\n",y[0],y[1]);
    float cut0=atof(getenv("CUT0")),cut1=atof(getenv("CUT1"));
#else
    const float cut0=10.f,cut1=9.f;
#endif
    int top=y[1]>y[0];
    if(y[top]>(top?cut1:cut0) && y[top]-y[1-top]>3.f)m->use=top+1;
    // Existing experts get first choice. Prior dialog turns bypass routing.
    if(m->extraData){
        linear(m,m->ff,m->z,&m->extraGate);
        float score=0.f;
        for(int j=0;j<96;j++)if(m->ff[j]>0)score+=m->ff[j]*m->extraScore[j];
#ifdef KLM_TEST_GATE
        const float cut=atof(getenv("CUT3"));
        fprintf(stderr,"new %.5f\n",score);
#else
        const float cut=6.f;
#endif
        int ok=supported(m,p,score);
        m->fallback=m->use;
        if(ok==3){m->use=3;m->tentative=1;}
        else if(!m->use && score>cut)m->use=3;
        else if(ok && (ok==2 || !m->use || m->topic>=102)){
            m->use=3;m->tentative=1;
        }
        if(m->use==3)swap_bank(m,ok==3);
    }
}

static void attend(klm *m,const float *query,const float *k,const float *v,int p,float *out) {
        for(int h=0;h<H;h++) {
            float max=-INFINITY;
            for(int t=0;t<=p;t++) {
                float s=0;for(int i=0;i<HD;i++)s+=query[h*HD+i]*k[t*D+h*HD+i];
                m->scores[t]=s/sqrtf((float)HD);if(m->scores[t]>max)max=m->scores[t];
            }
            float sum=0;for(int t=0;t<=p;t++) {m->scores[t]=expf(m->scores[t]-max);sum+=m->scores[t];}
            for(int i=0;i<HD;i++) {float s=0;for(int t=0;t<=p;t++)s+=m->scores[t]*v[t*D+h*HD+i];out[h*HD+i]=s/sum;}
        }
}

static void finish_block(klm *m,const Block *b) {
    linear(m,m->z,m->att,&b->o);for(int i=0;i<D;i++)m->x[i]+=m->z[i];
    norm(m->z,m->x,b->n2);linear(m,m->ff,m->z,&b->up);
    for(int i=0;i<b->up.rows;i++)if(m->ff[i]<0)m->ff[i]=0;
    linear(m,m->z,m->ff,&b->down);for(int i=0;i<D;i++)m->x[i]+=m->z[i];
}

#ifdef KLM_BPE
// Adapter widths need not be multiples of 16. Keep the small projections
// in FP32 with row-scaled W8 weights and no additional activation rounding.
static void small_project(const Matrix *w,const float *in,float *out,int relu) {
    for(int i=0;i<w->rows;i++) {
        const int8_t *row=w->w+i*w->cols;
        float sum=0;
        for(int j=0;j<w->cols;j++)sum+=row[j]*in[j];
        out[i]=(relu && sum<0)?0:sum*w->scale[i];
    }
}

static int loop_depth(klm *m,const float *x,int *late) {
    if(!m->thresholds)return m->loop_gate!=NULL;
    float sq=0;
    for(int i=0;i<D;i++)sq+=x[i]*x[i];
    float scale=16.f/fmaxf(1.e-12f,sqrtf(sq));
    if(m->cutoff) {
        small_project(&m->late,x,m->ff,1);
        float score=0;
        for(int i=0;i<3;i++)score+=m->ff[i]*m->readout[i];
        if(score*scale>*m->cutoff)*late=2;
    }
    small_project(&m->router,x,m->ff,1);
    for(int j=1;j>=0;j--) {
        float score=0;
        for(int i=0;i<24;i++)score+=m->ff[i]*m->exit_scores[j*24+i];
        if(score*scale>m->thresholds[j])return j+1;
    }
    return 0;
}

// Only the separator re-reads the first-pass KV. Save its original
// activation in the idle logits buffer, also when x aliases m->x.
static void refine_separator(klm *m,float *x,const float *k,const float *v,int p) {
    const Block *b=&m->block[2];
    Matrix query=b->qkv;
    query.rows=D;
    // v5 retains the v4 router for the first pair, then chooses
    // the two late passes. Neither writes to the first-pass KV cache.
    int late=0;
    const int early=loop_depth(m,x,&late);
    m->refinements=early+late;
    for(int i=0;i<m->refinements;i++) {
        const int r=i<early?i:2+i-early;
        memcpy(m->logits,x,D*sizeof(float));
        for(int j=0;j<D;j++)m->x[j]=m->logits[j]+(m->step[r]?m->step[r][j]:0);
        norm(m->z,m->x,b->n1);
        linear(m,m->qkv,m->z,&query);
        attend(m,m->qkv,k,v,p,m->att);
        finish_block(m,b);
        for(int j=0;j<D;j++)m->z[j]=m->x[j]-(m->logits[j]+(m->step[r]?m->step[r][j]:0));
        if(m->thresholds) {
            small_project(&m->down[r],m->z,m->ff,1);
            small_project(&m->up[r],m->ff,m->att,0);
            for(int j=0;j<D;j++)x[j]=m->logits[j]+(m->gain[r][j]*m->z[j]+m->att[j]);
            continue;
        }
        // v3 has one unconditional step with a floating point adapter.
        for(int i=0;i<16;i++) {
            float a=0;
            for(int j=0;j<D;j++)a+=m->reduce[i*D+j]*m->z[j];
            m->ff[i]=a>0?a:0;
        }
        for(int j=0;j<D;j++) {
            float a=0;
            for(int i=0;i<16;i++)a+=m->expand[j*16+i]*m->ff[i];
            x[j]=m->logits[j]+(m->loop_gate[j]*m->z[j]+a);
        }
    }
}
int klm_refinements(const klm *m) {return m->refinements;}
#endif

static int choose(klm *m,float *logits) {
    if(logits)memcpy(logits,m->logits,sizeof(m->logits));
    int best=3;
    for(int i=3;i<V;i++) {
        if(!isfinite(m->logits[i]))return -2;
#ifdef KLM_BPE
        int valid=i==3 || (i>=5 && m->tokens[i*TOKEN_STRIDE]);
#else
        int valid=i==3 || m->chars[i];
#endif
        if(i!=4 && valid && m->logits[i]>m->logits[best])best=i;
    }
    return best;
}

static int predict_next(klm *m,float *logits) {
    norm(m->z,m->x,m->norm);linear(m,m->logits,m->z,&m->emb);
    return choose(m,logits);
}

// A Walsh row is the learned topic's orthogonal input code. Only the final
// block receives it. QKV remain shared, so fallback cannot alter KV history.
static inline void condition(klm *m) {
    if(m->use!=3 || !m->topic)return;
    float energy=0;
    for(int i=0;i<D;i++)energy+=m->att[i]*m->att[i];
#ifdef KLM_TEST_GATE
    const float factor=atof(getenv("POWER"));
#else
    #ifdef BANK_TEST
    const float factor=m->bank?atof(getenv("LEVEL")):.94f;
#else
    const float factor=m->bank?1.12f:.94f;
#endif
#endif
    float scale=sqrtf(energy*(1.f/D));
    if(m->bank>=2){
        // Combine two independent Walsh rows, never an answer ID.
#ifdef FOLLOW_TEST
        const float strength=atof(getenv("LEVEL"));
#else
        const float strength=m->bank>=5 ? 1.10f : 0.98f;
#endif
        float amp=strength*scale;
        for(int i=0;i<D;i++){
            unsigned a=i&(m->bank==2?m->scene:m->topic),b=i&(64+(m->bank==2?m->request:m->aspect));
            a^=a>>4;b^=b>>4;
            int x=(0x6996u>>(a&15))&1,y=(0x6996u>>(b&15))&1;
            m->att[i]+=amp*(2-2*(x+y));
        }
        return;
    }
    float amp=factor*scale;
    for(int i=0;i<D;i++){
        unsigned v=i & m->topic;
        v^=v>>4;
        m->att[i]+= ((0x6996u>>(v&15))&1)?-amp:amp;
    }
}
// Meguru-style tied recurrence with a learned second-step embedding.
// Only the query is recomputed. No duplicate K/V history is allocated.
static inline int repeat105(const klm *m){
    return m->use==3 && m->bank>=5 && m->depth105[m->bank-5]==2;
}
static void second105(klm *m,const Block *b,int pos){
    const float *step=(const float*)(m->journal[m->bank-3]+journalMatrix);
    for(int i=0;i<D;i++)m->x[i]+=step[i];
    norm(m->z,m->x,b->n1);
    Matrix q=b->qkv;q.rows=D;
    linear(m,m->qkv,m->z,&q);
    const float *k=m->kv+(size_t)(2*(L-1))*T*D;
    attend(m,m->qkv,k,k+T*D,pos,m->att);
    condition(m);
    finish_block(m,b);
}
// Last-layer Q/K/V and attention are shared across experts. Keep the input
// in dead QKV scratch and fall back before the first token is committed.
static int final_choice(klm *m,const Block *b,float *logits){
    memcpy(m->qkv,m->x,sizeof(m->x));
    memcpy(m->qkv+D,m->att,sizeof(m->att));
    condition(m);
    finish_block(m,b);
    int token=predict_next(m,logits);
    if(m->tentative){
        m->tentative=0;
        float gap=1e9f;
        if(token<5)gap=-1.f;
        else for(int j=3;j<V;j++)if(j!=token && j!=4 && m->logits[token]-m->logits[j]<gap)
            gap=m->logits[token]-m->logits[j];
#ifdef KLM_TEST_GATE
        fprintf(stderr,"margin %.5f\n",gap);
        const float min_gap=atof(getenv("MARGIN"));
#else
        const float min_gap=2.5f;
#endif
        if(gap<min_gap){
            m->use=m->fallback;
            memcpy(m->att,m->qkv+D,sizeof(m->att));
            memcpy(m->x,m->qkv,sizeof(m->x));
            finish_block(m,m->use?&m->experts[m->use-1]:&m->block[L-1]);
            token=predict_next(m,logits);
        }
    }
    return token;
}

/* The last projection in predict_next leaves the quantized normalized
   state in scratch. Valid only until the next decoder call. */
const int8_t *klm_draft_state(const klm *m) {return m->quant;}

static int step(klm *m,int token,float *logits,int prefix) {
    if(!m || token<0 || token>=V || m->position>=T)return -1;
    int p=m->position; m->prefix[p]=token;
    for(int i=0;i<D;i++)m->x[i]=m->emb.w[token*D+i]*m->emb.scale[token]+m->pos[p*D+i];
    for(int l=0;l<L;l++) {
        Block *b=(l==3 && m->use)?&m->experts[m->use-1]:&m->block[l];norm(m->z,m->x,b->n1);linear(m,m->qkv,m->z,&b->qkv);
        float *k=m->kv+(size_t)(2*l)*T*D,*v=k+T*D;
        memcpy(k+p*D,m->qkv+D,D*4);memcpy(v+p*D,m->qkv+2*D,D*4);
        /* Earlier prompt positions only contribute KV to future tokens.
           Once the last layer has stored them its output is dead. */
        if(prefix && l==L-1) {m->position++;return 0;}
        attend(m,m->qkv,k,v,p,m->att);
        if(l==L-1 && m->tentative){ m->position++;return final_choice(m,b,logits); }
        if(l==L-1)condition(m);
        finish_block(m,b);
        if(l==L-1 && repeat105(m))second105(m,b,p);
#ifdef KLM_BPE
        if(l==2 && token==2){refine_separator(m,m->x,k,v,p);route_expert(m,m->x,p);}
#endif
    }
    m->position++;
    return predict_next(m,logits);
}
int klm_step(klm *m,int token,float *logits) {return step(m,token,logits,0);}
int klm_prefill_token(klm *m,int token) {return step(m,token,NULL,1);}
/* Reuse each PSRAM weight row across several prompt positions. The
   attention loop still sees only keys up to and including its position. */
enum { BATCH=KLM_BATCH };
typedef struct {
    float scale[BATCH];
    /* Long prompts can use a wider batch without reserving the maximum
       internal RAM on every short speculative decode. */
    _Alignas(16) int8_t q[][F];
} Packed;

static void pack_input(Packed *b,int i,const float *src,const Matrix *w) {
    b->scale[i]=pack_row(b->q[i],src,w);
}
static void project_batch(const Packed *b,int n,const Matrix *w,float *out) {
#ifdef KLM_S3_PROJECT
    if (w->dma_ready && klm_project_s3(w->w, w->scale, w->rows, w->cols,
                                       &b->q[0][0], F, b->scale, n, out)) return;
#endif
    for(int o=0;o<w->rows;o++) {
        const int8_t *row=w->w+(size_t)o*w->cols;
        for(int i=0;i<n;i++)
            out[i*w->rows+o]=(float)dot(row,b->q[i],w->cols)*b->scale[i]*w->scale[o];
    }
}
/* A draft needs all output distributions. Each row attends only to
   its own past, so an incorrect suffix can be dropped without replay. */
static int batch_forward(klm *m,const int *ids,int n,int predict,float *logits,int *used) {
    if(!m || !ids || n<1 || n>BATCH || m->position>T-n)return -1;
    for(int i=0;i<n;i++)if(ids[i]<0 || ids[i]>=V)return -1;
    Packed *b=n>1 ? alloc_mem(sizeof(Packed)+(size_t)n*F,1) : NULL;
    const int width=F>3*D?F:3*D;
    const int scratch=used && V>width ? V : width;
    float *x=b ? alloc_mem((size_t)n*(D+scratch)*sizeof(float),0) : NULL;
    if(!x) {
        free(b);
        if(used)return klm_step(m,ids[0],logits);
        for(int i=0;i<n-predict;i++)if(klm_prefill_token(m,ids[i]))return -1;
        return predict ? klm_step(m,ids[n-1],logits) : 0;
    }
    float *tmp=x+n*D;
    int base=m->position; for(int j=0;j<n;j++)m->prefix[base+j]=ids[j];
    for(int i=0;i<n;i++)for(int j=0;j<D;j++)
        x[i*D+j]=m->emb.w[ids[i]*D+j]*m->emb.scale[ids[i]]+m->pos[(base+i)*D+j];
    for(int l=0;l<L;l++) {
        const Block *blk=(l==3 && m->use)?&m->experts[m->use-1]:&m->block[l];
        float *k=m->kv+(size_t)(2*l)*T*D,*v=k+T*D;
        for(int i=0;i<n;i++) {
            norm(m->z,x+i*D,blk->n1);
            pack_input(b,i,m->z,&blk->qkv);
        }
        project_batch(b,n,&blk->qkv,tmp);
        for(int i=0;i<n;i++) {
            int p=base+i;
            float *q=tmp+i*3*D;
            memcpy(k+p*D,q+D,D*sizeof(float));
            memcpy(v+p*D,q+2*D,D*sizeof(float));
            if(l==L-1 && !used)continue;
            attend(m,q,k,v,p,m->att);
            if(l==L-1)condition(m);
            pack_input(b,i,m->att,&blk->o);
        }
        if(l==L-1 && !used) {
            /* Only the final prompt position needs this block's output.
               Its Q has already been projected with the rest of the batch. */
            if(predict) {
                memcpy(m->x,x+(n-1)*D,D*sizeof(float));
                attend(m,tmp+(n-1)*3*D,k,v,base+n-1,m->att);
                if(m->tentative){
                    int chosen=final_choice(m,blk,logits);
                    m->position+=n;
                    free(x);free(b);
                    return chosen;
                }
                condition(m);
                finish_block(m,blk);
                if(repeat105(m))second105(m,blk,base+n-1);
            }
            break;
        }
        int repeats=l==L-1 && repeat105(m)?2:1;
        for(int pass=0;pass<repeats;pass++){
        if(pass){
            const float *embed=(const float*)(m->journal[m->bank-3]+journalMatrix);
            for(int i=0;i<n;i++){
                for(int j=0;j<D;j++)x[i*D+j]+=embed[j];
                norm(m->z,x+i*D,blk->n1);pack_input(b,i,m->z,&blk->qkv);
            }
            Matrix query=blk->qkv;query.rows=D;
            project_batch(b,n,&query,tmp);
            for(int i=0;i<n;i++){
                attend(m,tmp+i*D,k,v,base+i,m->att);
                condition(m);pack_input(b,i,m->att,&blk->o);
            }
        }
        project_batch(b,n,&blk->o,tmp);
        for(int j=0;j<n*D;j++)x[j]+=tmp[j];
        for(int i=0;i<n;i++) {
            norm(m->z,x+i*D,blk->n2);
            pack_input(b,i,m->z,&blk->up);
        }
        project_batch(b,n,&blk->up,tmp);
        int width=blk->up.rows;
        for(int j=0;j<n*width;j++)if(tmp[j]<0)tmp[j]=0;
        for(int i=0;i<n;i++)pack_input(b,i,tmp+i*width,&blk->down);
        project_batch(b,n,&blk->down,tmp);
        for(int j=0;j<n*D;j++)x[j]+=tmp[j];
#ifdef KLM_BPE
        }
        if(l==2) {
            for(int i=0;i<n;i++)if(ids[i]==2){refine_separator(m,x+i*D,k,v,base+i);route_expert(m,x+i*D,base+i);}
        }
#endif
    }
    if(used) {
        for(int i=0;i<n;i++) {
            norm(m->z,x+i*D,m->norm);
            pack_input(b,i,m->z,&m->emb);
        }
        project_batch(b,n,&m->emb,tmp);
        int next;
        do {
            memcpy(m->logits,tmp+(*used-1)*V,V*sizeof(float));
            next=choose(m,NULL);
            if(*used==n || next!=ids[*used])break;
            ++*used;
        } while(1);
        if(logits)memcpy(logits,m->logits,V*sizeof(float));
        /* Unconfirmed KV rows are out of range and overwritten on reuse. */
        m->position+=*used;
        free(x);free(b);
        return next;
    }
    m->position+=n;
    free(x);free(b);
    return predict ? predict_next(m,logits) : 0;
}
int klm_prefill(klm *m,const int *ids,int n) {
    return batch_forward(m,ids,n,0,NULL,NULL);
}
int klm_prompt(klm *m,const int *ids,int n,float *logits) {
    return batch_forward(m,ids,n,1,logits,NULL);
}
int klm_verify(klm *m,const int *ids,int n,int *used,float *logits) {
    if(!m || !ids || !used || n<1 || n>BATCH || m->position>=T)return -1;
    for(int i=0;i<n;i++)if(ids[i]<5 || ids[i]>=V)return -1;
    if(n>T-m->position)n=T-m->position;
    *used=1;
    if(n==1)return klm_step(m,ids[0],logits);
    return batch_forward(m,ids,n,1,logits,used);
}
int klm_encode(const klm *m,const char *text,int *ids,int capacity) {
    if(!m || !text || !ids || capacity<3)return -1;
    const unsigned char *p=(const unsigned char*)text;int n=0;ids[n++]=1;
    while(*p) {
        uint32_t cp=*p++;
        if(cp<128) {if(cp==' ' || cp=='\t')continue;if(cp=='?')cp=0xff1f;if(cp=='!')cp=0xff01;}
        else if(cp>=0xe0 && cp<=0xef) {
            if(!p[0] || !p[1] || (p[0]&0xc0)!=0x80 || (p[1]&0xc0)!=0x80)return -2;
            cp=((cp&15)<<12)|((p[0]&63)<<6)|(p[1]&63);p+=2;
            if(cp<0x800 || (cp>=0xd800 && cp<=0xdfff))return -2;
        } else return -2;
        if(cp==0x3000)continue;
        if(cp>=0x30a1 && cp<=0x30f6)cp-=0x60;
        int id=-1;for(int i=5;i<V;i++)if(cp==m->chars[i]) {id=i;break;}
        if(id<0)return -3; /* no silent UNK substitution */
        if(n>=capacity-1)return -4;
        ids[n++]=id;
    }
    if(n==1)return -5;
#ifdef KLM_BPE
    /* Lowest-rank available pair, leftmost on ties: matches tokenizers BPE. */
    for(;;) {
        int rank=m->merge_count,where=-1;
        for(int pos=1;pos<n-1;pos++)for(int j=0;j<rank;j++) {
            if(ids[pos]==m->merges[3*j] && ids[pos+1]==m->merges[3*j+1]) {rank=j;where=pos;break;}
        }
        if(where<0)break;
        ids[where]=m->merges[3*rank+2];
        memmove(ids+where+1,ids+where+2,(size_t)(n-where-2)*sizeof(*ids));n--;
    }
#endif
    ids[n++]=2;return n;
}
int klm_append(const klm *m,int token,char *out,size_t capacity) {
#ifdef KLM_BPE
    if(!m || token<5 || token>=V || !out)return -1;
    const uint8_t *row=m->tokens+token*TOKEN_STRIDE;size_t n=strlen(out),need=row[0];
    if(!need || n+need>=capacity)return -1;
    memcpy(out+n,row+1,need);out[n+need]=0;return 0;
#else
    if(!m || token<5 || token>=V || !m->chars[token] || !out)return -1;
    uint32_t cp=m->chars[token];size_t n=strlen(out),need=cp<128?1:3;
    if(n+need>=capacity)return -1;
    if(need==1)out[n++]=(char)cp;
    else {out[n++]=(char)(0xe0|(cp>>12));out[n++]=(char)(0x80|((cp>>6)&63));out[n++]=(char)(0x80|(cp&63));}
    out[n]=0;return 0;
#endif
}

int klm_tts_text(const char *text,char *out,size_t capacity) {
    if(!text || !out || !capacity)return -1;
    size_t n=0;out[0]=0;
    while(*text) {
        char mark=0;size_t consumed=1;
        if(!strncmp(text,"。",3) || !strncmp(text,"、",3) || !strncmp(text,"！",3)) {mark='#';consumed=3;}
        else if(!strncmp(text,"？",3)) {mark='?';consumed=3;}
        if(n+1>=capacity) {out[0]=0;return -1;}
        out[n++]=mark?mark:*text;text+=consumed;
    }
    out[n]=0;return (int)n;
}

void klm_baseline(klm*m,int on){m->skipJournal=on;}
