#!/usr/bin/env bash
# Export a checkpoint and evaluate it on the development and v4 regression suites.
set -eu
cd "$(dirname "$0")/../../.."
py=${PYTHON:-python3}
d=.cache/stackchan-slm-v5
base=.cache/stackchan-slm-v4/c5-2100-1
run=$1
step=$2
alpha=$3
parent=${4:-$base/model.safetensors}
name=${5:-$run-$step-$alpha}
"$py" tiny_lm/blend_bpe.py --parent "$parent" --tuned "$d/$run/step-$step.safetensors" \
    --alpha "$alpha" --tokenizer .cache/slm-v3-data-c/tokenizer.json --out "$d/$name" >"$d/$name-export.log"
"$py" stackchan/training/corrections/score.py "$d/$name/model.bin" dev "$d/dev-$name.json"
"$py" stackchan/training/evaluate.py "$d/$name/model.bin" dev "$d/legacy-$name.json"
"$py" stackchan/training/evaluate.py "$d/$name/model.bin" holdout "$d/v4reg-$name.json"
