# chibi for StackChan K151

Simulacra, Inc. — [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts/tree/f1d97065f3bd87586e2af41aef24e9acc8569c95), [chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi/tree/d76d99c3c193db5bdd3086cb1723e80fb70749fd) and [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime/tree/2f92f5b1e471a8f871525d7263858e7fcabace5b) are licensed under Apache License 2.0. The upstream TTS implementation draws on [tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem (n4ze3m).

Up to v0.3.0 this project ported the runtime and mora table to ESP32-S3, changed the numeric kernels and streaming schedule, retained the upstream TTS INT4 weights, selected mio, pruned and quantized the kana/accent subset of chibi-yomi and repacked tensors into five flash regions. This distribution contains no Kohaku or sanoTTS voice weights.

v0.4.0 retains the distilled mio decoder and quantized encoder. The kana front end now uses a separate Fast student (see [LexiBit-Yomi](LexiBit-Yomi.md)). The three flash files also include an excitation noise table.
