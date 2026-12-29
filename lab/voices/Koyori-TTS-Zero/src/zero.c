// SPDX-License-Identifier: Apache-2.0
/* Koyori-TTS Zero. 16 MHz ATmega328P or a host reference build. */
#include <stdint.h>
#ifdef __AVR__
#include <avr/io.h>
#include <avr/interrupt.h>
#include <avr/pgmspace.h>
#include <util/delay_basic.h>
#define FLASH PROGMEM
#define GET(p) pgm_read_byte(p)
#else
#include <stdio.h>
#ifdef _WIN32
#include <io.h>
#endif
#define FLASH
#define GET(p) (*(p))
#endif
#include "voice.h"
#define UNO_SPEAKER 3
#define FN __attribute__((noinline,noclone))
enum { PAUSE=3, EOS=255, MASK=63, ACCENT=64, NUCLEUS=128 };

#ifdef __AVR__
enum { FIFO=128 };
static volatile uint8_t queue[FIFO],head,tail,underrun;
ISR(TIMER2_COMPA_vect) {
    if (head==tail) { underrun=1; return; }
    OCR1AL=queue[tail];
    tail=(tail+1)&(FIFO-1);
}
static void report_P(const char *msg);
static void pwm_bias(void) {
    DDRB|=_BV(PB1);
    TCCR1A=_BV(COM1A1)|_BV(WGM11);
    ICR1=249;
#if RATE != 16000 || F_CPU != 16000000UL
#error "UNO_SPEAKER is for 16 kHz on the 16 MHz Uno"
#endif
    /* Charge the output coupling capacitor gradually before starting Timer2.
       This runs once at boot. Reset and power-off are outside this ramp. */
    OCR1A=0;
    TCCR1B=_BV(WGM13)|_BV(WGM12)|_BV(CS10);
    for (uint8_t i=1;i<=125;i++) {
        _delay_loop_2(4000);
        OCR1AL=i;
    }
}
static FN void pwm_start(void) {
    report_P(PSTR("PLAY\n"));
    TIFR2=_BV(OCF2A);
    TCNT1=0;
    TCCR2A=_BV(WGM21);
    OCR2A=(2000000UL+RATE/2)/RATE-1;
    TCNT2=0;
    TCCR2B=_BV(CS21);
    TIMSK2=_BV(OCIE2A);
    sei();
}
static FN void output(uint8_t sample) {
    /* Skip leading silence. Start the timer at 127 queued samples. */
    if (!head && !TIMSK2 && sample==125) return;
    uint8_t next=(head+1)&(FIFO-1);
    if (next==tail) {
        if (!TIMSK2) pwm_start();
        while (next==tail) {}
    }
    queue[head]=sample;
    head=next;
}
#else
static inline void output(uint8_t sample) { putchar(sample); }
#endif

/* Saturate the signed 16-bit accumulation on overlap. */
static inline int16_t sat_add(int16_t a,int16_t b) {
#ifdef __AVR__
    __asm__ ("add %A0,%A1\n\tadc %B0,%B1\n\tbrvc 2f\n\t"
             "brpl 1f\n\tldi %A0,255\n\tldi %B0,127\n\trjmp 2f\n"
             "1: ldi %A0,0\n\tldi %B0,128\n2:"
             : "+d"(a) : "r"(b) : "cc");
    return a;
#else
    int16_t r;
    if (__builtin_add_overflow(a,b,&r)) {
        return a<0 ? INT16_MIN : INT16_MAX;
    }
    return r;
#endif
}

/* Expand the received UTF-8 line into tokens in the same storage. */
static uint8_t line[516],*input_ptr;
#include "frontend.h"
static uint8_t read_token(void) { return *input_ptr++; }
#include "synth.h"

#ifdef __AVR__
static void report_P(const char *msg) {
    uint8_t c;
    while ((c=GET(msg++))) {
        while (!(UCSR0A & _BV(UDRE0))) {}
        UDR0=c;
    }
}
#endif
#include "serial.h"
