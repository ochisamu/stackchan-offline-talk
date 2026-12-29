# chibi for StackChan K151

Simulacra, Inc. — [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts/tree/f1d97065f3bd87586e2af41aef24e9acc8569c95), [chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi/tree/d76d99c3c193db5bdd3086cb1723e80fb70749fd) and [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime/tree/2f92f5b1e471a8f871525d7263858e7fcabace5b) are licensed under Apache License 2.0. The upstream TTS implementation draws on [tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem (n4ze3m).

Up to v0.3.0 this project ported the runtime and mora table to ESP32-S3, changed the numeric kernels and streaming schedule, retained the upstream TTS INT4 weights, selected mio, pruned and quantized the kana/accent subset of chibi-yomi and repacked tensors into five flash regions. This distribution contains no Kohaku or sanoTTS voice weights.

v0.4.0 retains the distilled mio decoder and quantized encoder. The kana front end now uses a separate Fast student (see [LexiBit-Yomi](LexiBit-Yomi.md)). The three flash files also include an excitation noise table.

v0.9.0 uses the acoustic encoder from [mame-tts](https://github.com/shunmoridev/mame-tts/tree/df103c0fbfa4c4c5faf68404fb35f94f49831b5c), Copyright 2026 shunmoridev, Apache-2.0. We untied the shared blocks, added position features and a 144-to-192 projection, trained against the existing distilled mio teacher and exported quantized weights for ESP32-S3. The 210000.bin file contains the modified encoder. The original Japanese and English reading models from mame-tts are not bundled. Neither upstream project endorses this port.

v0.10.0 uses [kome-tts](https://github.com/satoru-net/kome-tts) for both encoder and decoder. The 30k architecture was retrained with chibi-tts mio as the teacher, packed for ESP32-S3, and adapted for dual-core, incremental PCM synthesis. See [upstream NOTICE](kome-NOTICE.txt). The ESP32 ports by kyoro ([kome](https://github.com/kyoro/kome-tts-esp32), [awa](https://github.com/kyoro/awa-tts-esp32)) informed the optimization work.
