// SPDX-License-Identifier: Apache-2.0
/* 115200 8N1, UTF-8 reading per line. Wait for READY before each line.
   Serial is half-duplex at the application level. No RX ISR during audio. */
static uint8_t parse_line(void) {
    /* In-place: one initial pause, at most one token per input byte, then
       a possible final pause and EOS. Kana consume at least three bytes. */
    uint8_t *dst=line,words=0;
    input_ptr=line+1;
    level=last_vowel=next_vowel=0;
    for (;;) {
        uint8_t tok=read_text_token();
        if (!tok) return 0;
        *dst++=tok;
        if (tok==EOS) break;
        if (tok!=PAUSE) words=1;
    }
    input_ptr=line;
    return words;
}
#ifdef __AVR__
int main(void) {
    UCSR0B=0;
    UBRR0=16;
    UCSR0A=_BV(U2X0);
    UCSR0C=_BV(UCSZ01)|_BV(UCSZ00);
    pwm_bias();
    for (;;) {
        UCSR0B=_BV(TXEN0)|_BV(RXEN0);
        report_P(PSTR("READY\n"));
        uint16_t n=0;
        for (;;) {
            while (!(UCSR0A&_BV(RXC0))) {}
            uint8_t flags=UCSR0A;
            uint8_t c=UDR0;
            if (flags&(_BV(FE0)|_BV(DOR0)|_BV(UPE0)) || !c) n=512;
            if (c=='\r' || c=='\n') {
                if (n) break;
            } else if (n<512) line[++n]=c;
        }
        UCSR0B=_BV(TXEN0);
        line[n+1]=line[n+2]=0;
        if (n==512 || !parse_line()) {
            report_P(PSTR("ERR\n"));
            continue;
        }
        head=tail=underrun=0;
        zero_speak();
        if (TIMSK2) while (head!=tail) {}
        cli();
        TIMSK2=0;
        TCCR2B=0;
        OCR1AL=125;
        report_P(underrun?PSTR("UNDERRUN\n"):PSTR("DONE\n"));
    }
}

#else
/* Host: one text line, or up to 511 raw phone tokens with --phones.
   stdout is a stream of unsigned 8-bit PWM values with silence at 125. */
#include <string.h>
int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(0,0x8000);
    _setmode(1,0x8000);
#endif
    size_t n=0;
    int raw=argc==2 && strcmp(argv[1],"--phones")==0;
    if (argc!=1 && !raw) return 2;
    for (int c; (c=getchar())!=EOF;) {
        if (!raw && (c=='\r' || c=='\n')) break;
        if (n>=511 || (raw ? ((c&MASK)>36) : c==0)) return 2;
        line[++n]=(uint8_t)c;
    }
    if (!n || ferror(stdin)) return 2;
    if (raw) {
        line[n+1]=EOS;
        input_ptr=line+1;
    } else {
        line[n+1]=0;
        if (!parse_line()) return 2;
    }
    zero_speak();
    return fflush(stdout) || ferror(stdout);
}
#endif
