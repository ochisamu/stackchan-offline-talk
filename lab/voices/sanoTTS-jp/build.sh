#!/bin/bash
set -eu
cd "$(dirname "$0")"
echo 'a1eb6b0812e2ad2a228836088a3e34160cb66731492fb957a5891605db2fa1b6  saanotts-jp-v4-int8.bin' | sha256sum -c -
emcc -std=c11 -O3 -msimd128 -ffp-contract=off -Icsrc csrc/{fft,saanotts,saanotts_int8,saanotts_stream,g2p}.c bridge.c -lm --no-entry -sSTACK_SIZE=1048576 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=8388608 -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,ccall -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node -o sano.mjs
