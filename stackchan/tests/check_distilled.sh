#!/usr/bin/env bash
# Host check only. No USB access.
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=.cache/chibi-lab
grep -q '^#define K151_DISTILLED ' "$dir/chibi_layout.inc"
out=$(mktemp -d)
trap 'rm -f "$out"/{tts.o,synth.o,check}; rmdir "$out"' EXIT
for unit in tts synth; do
    "${CXX:-c++}" -std=c++17 -O3 -DCHIBI_MAPPED -Dchibi=student -c "stackchan/chibi/student/$unit.cpp" -o "$out/$unit.o"
done
"${CXX:-c++}" -std=c++20 -O2 -I"$dir" stackchan/tests/chibi_distilled_test.cpp stackchan/chibi/chibi.cpp "$out"/*.o -lz -o "$out/check"
(cd "$dir"; "$out/check" "$@")
