#!/bin/bash
set -eu
cd "$(dirname "$0")"
fw=../../demo/src/firmware/stackchan
A="$fw/asr_s3"
mkdir -p ../assets
flags=(-O3 -ffp-contract=off -msimd128 -std=c++20 -fexceptions --use-port=zlib -fno-ident -DK151_LEXIBIT)
ld=(--no-entry -sSTACK_SIZE=1048576 -sINITIAL_MEMORY=8388608 -sALLOW_MEMORY_GROWTH=1 -sEXPORTED_RUNTIME_METHODS=FS,ccall,HEAPU8,HEAP16,HEAPF32,UTF8ToString -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node)
one(){
 local k=$1
 local -a defs=()
 if [[ $k = q* ]];then
   if [[ $k = q3 ]];then defs=(-DK151_FULL_Q3 -DK151_ASR12); fi
   em++ "${flags[@]}" -DK151_ENC_PREVIEW -DK151_DEEP_ASR -DLAB_ASR "${defs[@]}" -I"$A" -I"$A/include" "$A"/src/*.cpp native.cpp "${ld[@]}" -o "../assets/$k.mjs"
 else
   local C=classic
   if [[ $k = kome ]];then C="$fw/chibi"; fi
   if [[ $k = hybrid ]];then defs=(-DK151_MAME_HYBRID -DK151_MAME_CRC=3335377511u);fi
   local tmp=$(mktemp -d)
   for f in synth tts;do
     em++ "${flags[@]}" -DCHIBI_MAPPED -Dchibi=student "${defs[@]}" -I"$C" -c "$C/student/$f.cpp" -o "$tmp/$f.o"
   done
   em++ "${flags[@]}" -DCHIBI_MAPPED "${defs[@]}" -I"$C" "$C/lexibit/kana.cpp" native.cpp "$tmp"/*.o "${ld[@]}" -o "../assets/$k.mjs"
   rm -f "$tmp/tts.o" "$tmp/synth.o";rmdir "$tmp"
 fi
}
if [[ $# = 0 ]];then set -- q3 q4 chibi hybrid kome;fi
for k in "$@";do one "$k";done
