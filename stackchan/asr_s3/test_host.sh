#!/usr/bin/env bash
# Run after idf.py build. All model files and PCM stay outside the source tree.
set -euo pipefail
cd "$(dirname "$0")"
build="${BUILD:-$PWD/../../.cache/build}"
testdir="$build/asr6-host"
fvad="$build/_deps/stackchan_fvad-src"
mkdir -p "$testdir"
g++ -std=c++17 -O2 -fsanitize=undefined -fno-sanitize-recover=all test_tile.cpp -o "$testdir/tiles"
"$testdir/tiles"
g++ -std=c++17 -O2 -DK151_FULL_Q3 -fsanitize=undefined -fno-sanitize-recover=all test_tile.cpp -o "$testdir/tiles3"
"$testdir/tiles3"
gcc -I"$fvad/include" -shared -fPIC -O2 "$fvad"/src/{*.c,vad/*.c,signal_processing/*.c} -o "$testdir/libfvad.so"
g++ -O2 -std=c++17 -I"$fvad/include" prepare_test.cpp -L"$testdir" -Wl,-rpath,'$ORIGIN' -lfvad -o "$testdir/prepare"
g++ -O3 -ffp-contract=off -DASR6_TEST_ENCODER -Iinclude -std=c++17 smoke.cpp src/*.cpp -pthread -lz -o "$testdir/smoke"
if (( $# > 1 )); then
    "$testdir/smoke" "$@"
fi
