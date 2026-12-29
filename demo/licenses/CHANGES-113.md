# スタックチャンの部屋で使うモデルと変更点

[StackChan Offline Talk](https://github.com/ochisamu/stackchan-offline-talk) の[実機版 v0.10.0](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.10.0) で使うモデルを、ブラウザ向けに ikai が移植しました。以下はこのページの構成です。関連資料には実機版や以前の構成に関する表記も残しています。

- StackChan 日本語対話モデル v5 の派生版（ikai）。山下紗苗ほかの RealPersonaChat を読みへ変換し、語彙学習、StackChan 向けの追加学習、量子化を行いました。実機の話題別の追加重みと短期記憶処理を導入。model.bin と dialogue.bin について、自ら許諾できる権利を [CC BY-SA 4.0](CC-BY-SA-4.0.txt) で提供します。[学習元と変更の詳細](SLM-LICENSE.md)・[関連データ](dialogue-data-NOTICE.md)
- [chibi-asr](chibi-asr-NOTICE.md) は12層の3 bit 版を使用。ブラウザ向けに FFT と途中判定を接続し、専用の呼びかけモデルと併用します。wake.bin は判定に使う重みのみです。
- [LexiBit-Yomi](LexiBit-Yomi.md) を使って読みを求めます。
- [kome-tts](https://github.com/satoru-net/kome-tts) の構成を使い、公開版の [mio](chibi-NOTICE.md) を教師に再蒸留しました。推論には純 kome-30k の音響重み 97,952 バイトを使い、C++ の合成処理を WebAssembly に移植して確定した波形から出力します。[kome-tts の原文 NOTICE](kome-NOTICE.txt)・[Apache-2.0](LICENSE)
- 音声合成の元モデル、実機移植、最適化の参考となった実装は [chibi-tts](https://github.com/simulacra-inc/chibi-tts)、[あいろぐさんの chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32)、[mame-tts](https://github.com/shunmoridev/mame-tts)、kyoro さんの [kome-tts-esp32](https://github.com/kyoro/kome-tts-esp32) と [awa-tts-esp32](https://github.com/kyoro/awa-tts-esp32) です。
