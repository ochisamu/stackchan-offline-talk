# 学習データの出典

- 台本は森勢将雅氏らの [ROHAN4600](https://github.com/mmorise/rohan4600)（[CC0 1.0](https://github.com/mmorise/rohan4600/blob/main/LICENSE)）です。
- 学習用の音声は [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) で生成しました。音声設計のシードは 2081 です。Koyori は合成話者名です。実在の人物と声が似る場合があります。
- Irodori-TTS のモデルカードには MIT ライセンスと、無断の声の複製・なりすましや欺瞞目的の利用に関する制限が記載されています。上記モデルの重みや学習用音声は本配布物に含めません。

- 参考文献　Chihiro Arata, [Irodori-TTS v5 Technical Report](https://arxiv.org/abs/2612.20156), 2026.

## Nano の追加学習

[Tatoeba](https://tatoeba.org/en/terms_of_use) の日本語文14,000件を追加学習に使用しました。文章は © 各投稿者、[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)。[文ID・原文URL・ユーザー名](speakers/koyori/tatoeba.tsv) は[日本語詳細データ](https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences_detailed.tsv.bz2) の学習時の記録に基づきます。未設定の6,770件は「記載なし」としました。掲載名は初回投稿者や編集者全員を示すものではありません。文を選別して読み・音素・韻律特徴に変換し、教師モデルによる蒸留に使用しました。原文一覧は同梱していません。

## 読みとアクセント

読み推定器の学習資料は [bennexx/WJTSentDiL](https://huggingface.co/datasets/bennexx/WJTSentDiL#licenses) 由来の Wikipedia 60万文と Tatoeba 20万文、追加の日本語 Wikipedia 20万文。Open JTalk の出力を教師にし、英字補正表は頻出6,000件から1,312件を採用しました。アクセント推定は同じ母集団から選んだ学習6万文で pyopenjtalk-plus の出力を使用しました。WJTSentDiL の表示は CC BY-SA 4.0 で、データカードは各原資料の条件も参照しています。音響モデル用の tatoeba.tsv は、この100万文の帰属一覧を兼ねません。追加資料は[日本語Wikipedia 20231101](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ja) の各記事執筆者によるものです（CC BY-SA 3.0 / GFDL）。読みの教師には [pyopenjtalk-plus](https://github.com/tsukumijima/pyopenjtalk-plus) を使用しました。補正表はブラウザ1,312組、C++ 1,311組です。システム辞書本体や学習用の原文一覧は含みません。使用した辞書の[権利表示](models/frontend/DICTIONARY-COPYING.txt)を添付します。

配布版の英字補正表のキーは ASCII で最長14文字です。学習資料に対する権利は各権利者に帰属します。原資料を再利用する場合は [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)・[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) など該当する条件を確認してください。

## WebAssembly

ブラウザ版は漢字の読み推定器も同梱します。WASI SDK 25 を使用しています。[WebAssembly ランタイムの権利表示](WASM-NOTICES.txt)を参照してください。

## ビルドとテスト

| 依存関係 | 用途 |
| --- | --- |
| [M5Unified](https://github.com/m5stack/M5Unified)・[M5GFX](https://github.com/m5stack/M5GFX) 各 0.3.0 | 画面・音声入出力。MIT 本文を下記に収録 |
| [pioarduino](https://github.com/pioarduino/platform-espressif32)・[Arduino ESP32](https://github.com/espressif/arduino-esp32)・[ESP-DSP](https://github.com/espressif/esp-dsp) | ESP32・ESP32-C3・ESP32-S3・ESP32-P4 のビルド環境、ランタイム、FFT |

バージョン指定は [platformio.ini](platformio.ini) を参照してください。バイナリ配布前には、実際にリンクしたランタイムと推移的依存関係のライセンス・表示義務も確認してください。

## M5Unified

~~~text
MIT License

Copyright (c) 2021 M5Stack

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## M5GFX

~~~text
MIT License

Copyright (c) 2021 M5Stack

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~
