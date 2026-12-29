# SPDX-License-Identifier: Apache-2.0
# Compile the upstream host path without stdio or a serial loop.
from pathlib import Path
import subprocess,sys
p=Path(__file__).resolve().parent
src=(p/'src/zero.c').read_text().replace('#include <stdio.h>', '''
static unsigned char pcm[192000];
static unsigned count;
static void putchar_sample(unsigned char x){if(count<sizeof pcm)pcm[count++]=x;}
''').replace('putchar(sample)','putchar_sample(sample)')
src=src.replace('#include "serial.h"',(p/'src/serial.h').read_text().split('#ifdef __AVR__')[0])
src+="""
unsigned char *input(void){return line+1;}
unsigned char *audio(void){return pcm;}
int render(void){
    count=0;
    if(!parse_line())return -1;
    zero_speak();
    return count==sizeof pcm?-1:(int)count;
}
"""
subprocess.run([sys.argv[1] if len(sys.argv)>1 else 'clang','--target=wasm32','-x','c','-','-nostdlib','-fno-builtin','-O3','-Wno-unknown-attributes','-Isrc','-Ispeakers/koyori/model','-Wl,--no-entry,--export=input,--export=audio,--export=render,--strip-all','-o','zero.wasm'],input=src,text=True,cwd=p,check=True)
