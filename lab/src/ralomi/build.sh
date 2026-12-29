#!/bin/bash
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
python3 generate.py ../../assets/ralomi.espdl > "$tmp/plan.inc"
em++ -O3 -ffp-contract=off -msimd128 -std=c++20 -fno-ident -I"$tmp" voice.cpp features_compact.cpp --no-entry -sSTACK_SIZE=1048576 -sINITIAL_MEMORY=8388608 -sALLOW_MEMORY_GROWTH=1 -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,UTF8ToString -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node -o ../../assets/ralomi.mjs
rm -f "$tmp/plan.inc";rmdir "$tmp"
