#!/bin/bash
set -eu
r=$(realpath "$1")
out=$(realpath "$2")
mkdir -p "$out/models" "$out/licenses"
cd "$r"
sha256sum --check SHA256SUMS --quiet
cat 410000.bin ea0000.bin a50000.bin 3e0000.bin > "$out/models/asr.bin"
cp model.bin 210000.bin 9b0000.bin "$out/models"
cp e10000.bin "$out/models/833000.bin"
cp NOTICE LICENSE "$out/licenses/"
cp -r licenses/. "$out/licenses/"
cd "$out/models"
sha256sum *.bin >SHA256SUMS
