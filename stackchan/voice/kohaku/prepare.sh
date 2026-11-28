#!/usr/bin/env bash
# Run from experiments/offline-voice with the training Python environment active.
set -euo pipefail
work=.cache/kohaku-sano
core=third_party/sanoTTS-jp/csrc
voice=stackchan/voice/kohaku
mkdir -p "$work/3d/speakerlab/models/campplus"
fetch() {
    local url=$1 dest=$2 expected=$3
    if ! printf '%s  %s\n' "$expected" "$dest" | sha256sum --check --status 2>/dev/null; then
        curl --fail --location --retry 2 --silent --show-error "$url" -o "$dest.part"
        printf '%s  %s\n' "$expected" "$dest.part" | sha256sum --check --status
        mv "$dest.part" "$dest"
    fi
}
release=https://github.com/ayutaz/sanoTTS-jp/releases/download/v1.0.0
sources=https://raw.githubusercontent.com/modelscope/3D-Speaker/065629c313eaf1a01c65c640c46d77e61e9607b4/speakerlab/models/campplus
fetch "$release/saanotts-jp-v4-stage4.pt" "$work/base.pt" be5bf3f586cc6de741f91063fcf06e0b4a47ffce7f9e27cf5bd32e39fbfadcc6
fetch "$release/saanotts-jp-v4-int8.bin" "$work/original.bin" a1eb6b0812e2ad2a228836088a3e34160cb66731492fb957a5891605db2fa1b6
fetch "$sources/DTDNN.py" "$work/3d/speakerlab/models/campplus/DTDNN.py" 52272359361ef9f03a8b4198f50139301ce712833e777396940a5b437177cd34
fetch "$sources/layers.py" "$work/3d/speakerlab/models/campplus/layers.py" b3d28ad94d14b30fcd20c96d1d83516d4e44de733959460b358e90d97476adb8
fetch https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/campplus_cn_common.bin "$work/campplus_cn_common.bin" 3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8
fetch https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx "$work/speaker.onnx" 98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5
cc -O2 -shared -fPIC "$core/g2p.c" -o "$work/g2p.so"
cc -O3 -std=c11 -ffunction-sections -fdata-sections -Wl,--gc-sections -DSAAN_INT8_ACT=1 \
    -I"$core" -Itiny_lm -Istackchan/main "$voice/render.c" stackchan/main/speech_output.c tiny_lm/klm.c \
    "$core"/{saanotts,saanotts_int8,saanotts_stream,fft,g2p}.c -lm -o "$work/render"
