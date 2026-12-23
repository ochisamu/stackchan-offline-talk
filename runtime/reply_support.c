#include "reply_support.h"
#include "reply_assets.h"
#include <string.h>

/* Strip punctuation for caption lookup only. */
static int normalized(const char *s,char *out,size_t capacity) {
    size_t n=0;
    if(!s||!out||!capacity)return 0;
    while(*s) {
        size_t skip=0;
        if(*s==' '||*s=='\t'||*s=='?'||*s=='!'||*s=='.'||*s==',')skip=1;
        else if(!strncmp(s,"。",3)||!strncmp(s,"、",3)||!strncmp(s,"？",3)||!strncmp(s,"！",3))skip=3;
        if(skip){s+=skip;continue;}
        if(n+1>=capacity){out[0]=0;return 0;}
        out[n++]=*s++;
    }
    out[n]=0;return n>0;
}
const char *reply_display_text(const char *reading) {
    char clean[256];
    if(!normalized(reading,clean,sizeof(clean)))return reading;
    for(size_t i=0;i<sizeof(reply_captions)/sizeof(*reply_captions);i++)
        if(!strcmp(clean,reply_captions[i].reading))return reply_captions[i].display;
    return reading;
}
