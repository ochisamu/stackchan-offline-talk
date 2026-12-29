#!/bin/bash
set -eu
cd "$(dirname "$0")"
dir=${1:?demo path}
mkdir -p "$dir"
out=$(mktemp -d)
trap 'rm -f "$out"/*.o; rmdir "$out"' EXIT
C=firmware/stackchan/chibi
A=firmware/stackchan/asr_s3
V=${FVAD:?libfvad path}
flags=(-O3 "-ffile-prefix-map=$V=libfvad" -ffp-contract=off -msimd128 -Ifirmware/tiny_lm -DKLM_BATCH=20 -DKLM_BPE -DKLM_DIM=256 -DKLM_HEADS=8 -DKLM_FF=768 -DK151_ENC_PREVIEW -DK151_ASR12 -DK151_FULL_Q3 -DK151_DEEP_ASR -DK151_LEXIBIT -Ifirmware/stackchan/main -DCHIBI_MAPPED -I$C -I$A/include -I$A -I"$V/include")
cpp=(-std=c++20 -fexceptions --use-port=zlib)
for f in firmware/tiny_lm/klm.c "$V"/src/{*.c,vad/*.c,signal_processing/*.c};do
 o=$out/$(basename "$f").o
 emcc -include stdio.h "${flags[@]}" -c "$f" -o "$o"
done
for f in "$C"/student/{synth,tts}.cpp "$C"/lexibit/kana.cpp "$A"/src/*.cpp engine.cpp;do
 o=$out/$(basename "$f").o
 extra=()
 if [[ "$f" = */student/* ]];then extra=(-Dchibi=student);fi
 em++ "${flags[@]}" "${cpp[@]}" "${extra[@]}" -c "$f" -o "$o"
done
em++ "${flags[@]}" "${cpp[@]}" "$out"/*.o --no-entry -sSTACK_SIZE=4194304 -sINITIAL_MEMORY=67108864 -sALLOW_MEMORY_GROWTH=1 -sEXPORTED_RUNTIME_METHODS=FS,ccall,HEAP16,HEAPF32,UTF8ToString -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node -o "$dir/voice.mjs"
