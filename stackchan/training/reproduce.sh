#!/usr/bin/env bash
# Run on a CUDA host with the v3 source data and FP32 parent prepared.
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-python3}
d=.cache/stackchan-slm-v4
parent=.cache/slm-v3-merge-0.65/model.safetensors
tok=.cache/slm-v3-data-c/tokenizer.json
for cycle in 1 2 3 4; do
    "$py" stackchan/training/prepare.py "$cycle"
done
"$py" tiny_lm/dialogue_train.py --stage dialogue --dim 256 --bpe --data "$d/data-1" \
    --resume "$parent" --out "$d/train-1" --steps 1400 --lr .00012 --batch 64 \
    --checkpoint-every 700 --keep-checkpoints

pack() {
    "$py" tiny_lm/blend_bpe.py --parent "$1" --tuned "$2" --alpha "$3" --tokenizer "$tok" --out "$d/$4"
}
retain() {
    local cycle=$1 data=$2 start=$3 steps=$4
    shift 4
    "$py" stackchan/training/retain.py "$d/$start/model.safetensors" "$d/train-$cycle" \
        --data "$d/data-$data" --steps "$steps" "$@"
}
pack "$parent" "$d/train-1/step-1400.safetensors" 1 c1-1
retain 2 2 c1-1 2100
pack "$parent" "$d/train-2/step-700.safetensors" 1 c2-700-1
retain 3 3 c2-700-1 2800
pack "$parent" "$d/train-3/step-700.safetensors" 1 c3-700-1
retain 4 4 c3-700-1 2800
pack "$parent" "$d/train-4/step-2800.safetensors" 1 c4-2800-1
pack "$d/c4-2800-1/model.safetensors" "$d/c1-1/model.safetensors" .2 c4-copy0.2
retain 5 4 c4-copy0.2 2100 --teacher "$d/c4-copy0.2/model.safetensors" --focus-device
pack "$parent" "$d/train-5/step-2100.safetensors" 1 c5-2100-1

cc -O3 -std=c11 -DKLM_BPE=1 -DKLM_DIM=256 -DKLM_HEADS=8 -DKLM_FF=768 \
    tiny_lm/native.c tiny_lm/klm.c -lm -o "$d/klm-native"
for split in dev holdout; do
    "$py" stackchan/training/evaluate.py "$d/c5-2100-1/model.bin" "$split" \
        "$d/$split-reproduced.json" --native "$d/klm-native"
done
