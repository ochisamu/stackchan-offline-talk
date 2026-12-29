// SPDX-License-Identifier: Apache-2.0
/* Koyori-TTS Zero. 16 kHz, Q7 overlap-add. Only one symmetric half per entry.
   Sound is delayed by VR+1 samples so an early pulse cannot touch emitted data. */
static uint8_t context[2*WINDOW+1],cursor;
static uint16_t seed,phase;
static int16_t pitch_q4,ring[256];
static const uint8_t *previous;
#ifndef GAP
#define GAP 16
#endif
#include "phrase.h"

static inline uint16_t word_at(const uint8_t *p) {
    return GET(p)|((uint16_t)GET(p+1)<<8);
}
static FN const uint8_t *select_leaf(uint8_t l,uint8_t p,uint8_t r) {
    const uint8_t *a=nodes+word_at(root+2*p);
    for (;;) {
        uint8_t q=GET(a++),yes;
        if (q==255) return a;
        if (q<74) yes=q<37 ? (l==q) : (r==q-37);
        else yes=!!(GET(flags+(q<82 ? l:r)) & (1<<((q-74)&7)));
        if (yes) a+=word_at(a);
        a+=2;
    }
}
static FN void emit_sample(void) {
    int16_t x=ring[cursor];
    ring[cursor++]=0;
#if UNO_SPEAKER < 1 || UNO_SPEAKER > 4
#error "UNO_SPEAKER supports integer gains 1 to 4"
#endif
    /* Two knees, then a ceiling. Preserve the positive pulse polarity.
       The 2 x 2SC1815L emitter followers have less negative headroom.
       Work from Q7, not from the already rounded 8-bit PWM signal. */
    int16_t v=(((x>>3)*UNO_SPEAKER)+8)>>4;
    if (v > 48) v=48+((v-48+2)>>2);
    if (v > 72) v=72+((v-72+2)>>2);
    if (v < -24) v=-24-(((-v)-24+2)>>2);
    if (v < -36) v=-36-(((-v)-36+2)>>2);
    output((uint8_t)(125+(v < -42 ? -42 : v > 84 ? 84 : v)));
}
static inline void deposit(uint8_t i,int16_t y) {
    ring[i]=sat_add(ring[i],y);
}
static inline uint8_t scaled(uint8_t gain,uint8_t weight) {
    return ((uint16_t)gain*weight+64)>>7;
}
/* Interpolate at each impulse. Fractional periodic centers are shifted 0..4
   quarters towards the preceding sample. Noise has its own shape and clock. */
static FN void stamp(const uint8_t *a,const uint8_t *b,uint8_t mix,
                     uint8_t noise,uint8_t shift,uint8_t negate) {
    uint8_t ga=scaled(GET(a+2+noise),128-mix),gb=scaled(GET(b+2+noise),mix);
    if (!(ga|gb)) return;
    const uint8_t *table=noise ? aperiodic : periodic;
    uint8_t n=noise ? UR+1 : VR+1;
    const uint8_t *u=table+GET(a+noise)*n,*v=table+GET(b+noise)*n;
    uint8_t right=cursor+VR+1,left=right-1;
    int16_t last=0;
    for (uint8_t i=0;i<n;++i) {
        int16_t value=(int8_t)GET(u++)*ga+(int8_t)GET(v++)*gb;
        if (noise) {
            value=(value+4)>>3;
            if (negate) value=-value;
        }
        if (!i) {
            last=value;
            continue;
        }
        /* Each weighted sample lies between its neighbours. */
        int16_t d=((last-value+2)>>2)*shift;
        deposit(left--,value+d);
        deposit(right++,last-d);
        last=value;
    }
    /* Both end taps have already been tapered to near zero. */
    deposit(left,(last>>2)*shift);
    deposit(right,last-(last>>2)*shift);
}
static FN void sound(const uint8_t *a,const uint8_t *b,uint8_t mix) {
    uint8_t pitch=(pitch_q4+8)>>4;
    for (uint8_t j=0;j<32;j+=GAP) {
        seed^=seed<<7;
        seed^=seed>>9;
        seed^=seed<<8;
        uint8_t at=seed&(GAP-1);
        for (uint8_t i=0;i<GAP;++i) {
            if (i==at) stamp(a,b,mix,1,0,(seed>>8)&1);
            phase+=pitch;
            if (phase>=8192) {
                phase-=8192;
                uint8_t shift=(4*phase+(pitch>>1))/pitch;
                stamp(a,b,mix,0,shift,0);
            }
            emit_sample();
        }
    }
}
static FN void speak_phone(void) {
    uint8_t p=context[WINDOW]&MASK;
    const uint8_t *leaf=select_leaf(context[WINDOW-1]&MASK,p,context[WINDOW+1]&MASK);
    int16_t begin=GET(leaf+1),end=GET(leaf+2),dur=0;
    uint8_t pattern=0;
    uint8_t lo=WINDOW,hi=WINDOW;
    while (lo && (context[lo]&MASK)!=PAUSE) --lo;
    while (hi<2*WINDOW && (context[hi]&MASK)!=PAUSE) ++hi;
    for (uint8_t j=0;j<=2*WINDOW;++j) {
        uint8_t tok=context[j];
        uint8_t kind=(j<lo || j>hi || (tok&MASK)==PAUSE) ? 0 :
            (tok&NUCLEUS) ? 3 : (tok&ACCENT) ? 2 : 1;
        if (PHR_POS(j)) pattern=(pattern<<2)|kind;
        const uint8_t *w=prosody+j*12+3*kind;
        begin+=(int8_t)GET(w);
        end+=(int8_t)GET(w+1);
        dur+=(int8_t)GET(w+2);
    }
    pattern-=((pattern>>2)&60); /* skip unreachable pause combinations */
    int8_t delta=(int8_t)GET(phrase_delta+pattern);
    begin+=delta;
    end+=delta;
    if (dur < -28) dur=-28;
    if (dur > 36) dur=36;
    int16_t len=(GET(leaf)*(64+dur)+32)>>6;
    if (len<8) len=8;
    if (len>240) len=240;
    leaf+=3;
    /* Control points at bin centers. An extra crossfade at the phone edge
       prevents a discontinuity when adjacent leaves disagree. */
    uint16_t inc=(KNOTS*8192U)/len,pos=inc/2;
    for (uint8_t i=0;i<len;++i,pos+=inc) {
        int16_t target=begin+((end-begin)*i)/len;
        if (target<80) target=80;
        if (target>239) target=239;
        pitch_q4+=(target*16-pitch_q4+4)>>3;
        int16_t t=(pos>>6)-64;
        if (t>(KNOTS-1)*128) t=(KNOTS-1)*128;
        uint8_t index=t<0 ? 0 : t>>7;
        const uint8_t *a=leaf+index*4;
        const uint8_t *b=(t&127) ? a+4 : a;
        if (t<0) {
            b=a;
            if (previous) a=previous;
        }
        sound(a,b,t&127);
    }
    previous=leaf+4*(KNOTS-1);
}

static uint8_t next_phone(uint8_t *finished) {
    if (*finished) return PAUSE;
    uint8_t token=read_token();
    if ((token&MASK)>36) { *finished=1;return PAUSE; }
    if ((token&MASK)==0 || (token&MASK)==2) token+=((token&MASK)==0 ? 15:31);
    return token;
}
FN void zero_speak(void) {
    seed=2081; pitch_q4=154*16; phase=0; previous=0; cursor=0;
    for (uint16_t j=0;j<256;++j) ring[j]=0;
    for (uint8_t j=0;j<WINDOW;++j) context[j]=PAUSE;
    uint8_t pending=0,finished=0;
    for (uint8_t j=WINDOW;j<=2*WINDOW;++j) {
        context[j]=next_phone(&finished);
        if (!finished) pending++;
    }
    while (pending) {
        speak_phone();
        for (uint8_t j=0;j<2*WINDOW;++j) context[j]=context[j+1];
        context[2*WINDOW]=next_phone(&finished);
        if (finished) pending--;
    }
    for (uint8_t j=0;j<2*VR+1;++j) emit_sample();
}
