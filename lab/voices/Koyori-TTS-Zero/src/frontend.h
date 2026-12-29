// SPDX-License-Identifier: Apache-2.0
/* Streaming phonetic kana and roman letters, only a single look-ahead
   character. Japanese punctuation, ^ after nucleus, | resets the phrase. */
#include "kana.h"
static uint8_t ch,next_vowel,last_vowel,level;
static FN uint8_t read_char(void) {
#define BYTE() (*input_ptr++)
#define INVALID_CHAR 127
    uint8_t a=BYTE();
    if (a<128) return a>='A'&&a<='Z' ? a+32 : a;
    /* Invalid text is rejected before any sound is sent to D9. */
    if (a!=0xe3) return INVALID_CHAR;
    uint8_t b=BYTE();
    if (b<0x80 || b>0x83) return INVALID_CHAR;
    uint8_t c=BYTE();
    if ((c&0xc0)!=0x80) return INVALID_CHAR;
    uint8_t code=(b<<6)|(c&63);
    if (code==1 || code==2) return ',';
    if (code==0xfc) return '-';
    if (code>=0xa1) code-=96;
    return code>=0x41 && code<=0x93 ? code+63 : INVALID_CHAR;
#undef BYTE
#undef INVALID_CHAR
}
static inline uint8_t roman(uint8_t a) {
    return a>='a' && a<='z' ? GET(alphabet+a-'a') : 0;
}
static FN uint8_t read_text_token(void) {
    if (next_vowel) {
        uint8_t t=next_vowel;
        next_vowel=0;
        return t;
    }
    if (!level) {
        ch=read_char(); level=1;
        return PAUSE;
    }
    while (ch=='|' || ch==' ' || ch=='\'') {
        if (ch!='\'') level=1;
        ch=read_char();
    }
    if (!ch) {
        if (level==1) return EOS;
        level=1; return PAUSE;
    }
    uint8_t a=ch,b=0,v=0;
    ch=read_char();
    if (a==',' || a=='.' || a=='!' || a=='?') {
        level=1; return PAUSE;
    }
    if (a=='-') v=last_vowel;
    else if (a>=128) {
        uint8_t entry=GET(kana_rows+(a-128));
        b=GET(row_c+(entry>>3));
        v=GET(vowel+(entry&7));
        if (v==15 && (ch==194 || ch==196 || ch==198)) {
            uint8_t pal=GET(palatal+b);
            if (pal) {
                b=pal;
                v=ch==194 ? 4 : ch==196 ? 33 : 23;
                ch=read_char();
            }
        }
    } else {
        uint8_t c=roman(a);
        if (c&128) v=c&63;
        else if (a=='n' && !(roman(ch)&128) && ch!='y') v=1;
        else if (a=='q' || (a==ch && c)) v=26;
        else if (c) {
            b=c;
            if ((a=='c' || a=='s') && ch=='h') { b=a=='s' ? 30 : 7; ch=read_char(); }
            else if (a=='t' && ch=='s') { b=32; ch=read_char(); }
            else if (ch=='y') { b=GET(palatal+b); ch=read_char(); }
            if (!(roman(ch)&128)) {
                return 0;
            }
            v=roman(ch)&63; ch=read_char();
            if (v==15 && (b==29 || b==31 || b==36)) b=b==29 ? 30 : b==31 ? 7 : 16;
            if (v==33 && (b==31 || b==13)) b=b==31 ? 32 : 10;
        }
    }
    if (!v) {
        return 0;
    }
    last_vowel=v;
    uint8_t flags=level==2 ? ACCENT : 0;
    if (ch=='^') {
        flags=NUCLEUS|ACCENT;
        level=3; ch=read_char();
    } else if (level==1) level=2;
    if (!b) return v|flags;
    next_vowel=v|flags;
    return b|flags;
}
