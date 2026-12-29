#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")"
V=${FVAD:?Set FVAD to the unpacked libfvad v1.0 directory}
flags=(-Oz -DNDEBUG -I"$V/include" "-ffile-prefix-map=$V=libfvad")
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/*.o; rmdir "$tmp"' EXIT
for f in "$V"/src/{*.c,vad/*.c,signal_processing/*.c}; do
  emcc "${flags[@]}" -c "$f" -o "$tmp/$(basename "$f").o"
done
em++ "${flags[@]}" -std=c++20 -DK151_ASR12 -DK151_ENC_PREVIEW -fno-exceptions -ffp-contract=off vad.cpp "$tmp"/*.o --no-entry -sMALLOC=emmalloc -sFILESYSTEM=0 -sINITIAL_MEMORY=1048576 -sSTACK_SIZE=65536 -o ../assets/vad.wasm
