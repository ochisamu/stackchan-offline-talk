# 出典と第三者の権利表示

## 音声と台本

- Zero の教師は研究用 Koyori-TTS Large C です。話者 Koyori の学習用音声は [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) で設計シード2081を用いて合成しました。元モデルのモデルカードには MIT ライセンスと、無断の声の複製、なりすまし、欺瞞目的の利用に関する制限があります。教師の重み、学習用音声、元の台本は収録していません。
- 台本は森勢将雅氏らの [ROHAN4600](https://github.com/mmorise/rohan4600) です。[CC0 1.0](https://github.com/mmorise/rohan4600/blob/main/LICENSE)
- [Zero のモデルカード](speakers/koyori/MODEL_CARD.md)に含まれる制御表の説明と、[話者規約](speakers/koyori/NOTICE.md)を参照してください。

## 実装とテスト

- かなから音素への対応には [Koyori-TTS Pico](https://github.com/yossy79/Koyori-TTS-Pico) の研究で用いた音素体系を使用しています。Pico のニューラルネットワークの重みは含まれていません。
- ksasao さんの [Koyori-TTS Pico for Arduino](https://github.com/ksasao/koyori-tts-pico-for-arduino/tree/53a4c83d160a064ec442bea96313df8a7e6ab407) と [MSX 版](https://github.com/ksasao/koyori-tts-pico-for-msx) を参考にしました。Arduino 版の [avrsim.mjs](third_party/avrsim/avrsim.mjs) はテスト用に変更せず収録しています。Copyright 2026 ksasao、[Apache-2.0](LICENSE)、[原文の NOTICE](third_party/avrsim/NOTICE)。同ファイルは Uno に書き込まれません。
- 同梱ファームウェアは AVR GCC 7.3.0 と [avr-libc 2.0.0](https://github.com/avrdudes/avr-libc/tree/8c0baff524181d8a8a57889b352d2d326a1a08bb) で作成しました。[avr-libc の権利表示](third_party/avr-libc/LICENSE)・[ヘッダーの表示](third_party/avr-libc/headers.txt)・[GCC Runtime Library Exception 3.1](https://www.gnu.org/licenses/gcc-exception-3.1.html)。コンパイラ、Arduino IDE、AVRDUDE は同梱していません。

## 入力画面

- [tools/mecari.py](tools/mecari.py) と [tools/worker.cjs](tools/worker.cjs) は Koyori-TTS Large の読み変換部を Zero 向けに変更したものです。音響特徴量への変換を省略し、読みとアクセント記号を出力します。[元の NOTICE](third_party/mecari/NOTICE)・[Apache-2.0](LICENSE)
- Google の [Mecari](https://github.com/google/mecari) は日本語の読みとアクセントの推定に利用します。[Apache-2.0](third_party/mecari/LICENSE)。オプションの導入スクリプトは [固定版の配布元](https://huggingface.co/Yossy79/Koyori-TTS-Large/tree/9f80654b5a17678cd4b09d59ffe369ed1485f114) から Mecari のラッパー、WebAssembly と読みモデルを取得します。これら3ファイルは Zero のリポジトリに同梱しません。
- [pySerial](https://github.com/pyserial/pyserial) と [Node.js](https://nodejs.org/) は別途導入するツールです。
