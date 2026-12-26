#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from a separate directory containing the three mapped voice regions.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
flags=(-std=c++20 -O3 -ffp-contract=off -DCHIBI_MAPPED -DK151_LEXIBIT -I"$here/..")
mode=$1
case "$mode" in
    teacher) flags+=(-DK151_MAME_TEACHER) ;;
    baseline) ;;
    hybrid)
        crc=$(python3 -c 'import zlib, pathlib
data = pathlib.Path("210000.bin").read_bytes()
if len(data) != 469840: raise SystemExit("Expected a hybrid encoder")
print(zlib.crc32(data))')
        flags+=(-DK151_MAME_HYBRID "-DK151_MAME_CRC=${crc}u") ;;
    *) echo "Usage: bash host.sh teacher|baseline|hybrid" >&2; exit 1 ;;
esac
build=$(mktemp -d)
trap 'rm -f "$build/tts.o" "$build/synth.o"; rmdir "$build"' EXIT
for file in tts synth; do
    g++ "${flags[@]}" -Dchibi=student -c "$here/../student/$file.cpp" -o "$build/$file.o"
done
g++ "${flags[@]}" "$here/host.cpp" "$here/../lexibit/kana.cpp" "$build/tts.o" "$build/synth.o" -lz -o "$mode"
