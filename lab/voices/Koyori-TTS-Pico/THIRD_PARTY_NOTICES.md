# Koyori-TTS Pico の出典と権利表示

Pico の F_Color は [Koyori-TTS Nano v2.0.3](https://github.com/yossy79/Koyori-TTS-Nano/tree/v2.0.3) を教師にした派生モデルです。下記は教師の音響モデルに関する出典です。Pico の変更点は[モデルカード](speakers/koyori/MODEL_CARD.md)に記載しています。

## Nano の学習データの出典

- 台本は森勢将雅氏らの [ROHAN4600](https://github.com/mmorise/rohan4600)（[CC0 1.0](https://github.com/mmorise/rohan4600/blob/main/LICENSE)）です。
- 学習用の音声は [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) で生成しました。音声設計のシードは 2081 です。Koyori は合成話者名です。実在の人物と声が似る場合があります。
- Irodori-TTS のモデルカードには MIT ライセンスと、無断の声の複製・なりすましや欺瞞目的の利用に関する制限が記載されています。上記モデルの重みや学習用音声は本配布物に含めません。

- 参考文献　Chihiro Arata, [Irodori-TTS v5 Technical Report](https://arxiv.org/abs/2612.20156), 2026.

## Nano の追加学習

[Tatoeba](https://tatoeba.org/en/terms_of_use) の日本語文14,000件を追加学習に使用しました。文章は © 各投稿者、[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)。[文ID・原文URL・ユーザー名](speakers/koyori/tatoeba.tsv) は[日本語詳細データ](https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences_detailed.tsv.bz2) の学習時の記録に基づきます。未設定の6,770件は「記載なし」としました。掲載名は初回投稿者や編集者全員を示すものではありません。文を選別して読み・音素・韻律特徴に変換し、教師モデルによる蒸留に使用しました。原文一覧は同梱していません。

## ブラウザーで使うライブラリ

- [jsQR 1.4.0](https://github.com/cozmo/jsQR) by Cosmo Wolfe, Jefff Nelson and contributors. QR画像の復号に配布版の dist/jsQR.js をそのまま使用しています。[Apache License 2.0](docs/licenses/jsQR.txt)
- [qrcode-generator 2.0.4](https://github.com/kazuhikoarase/qrcode-generator) © 2009 Kazuhiko Arase. QR画像の生成に配布版の dist/qrcode.js をそのまま使用しています。[MIT License](docs/licenses/qrcode-generator.txt)
- QRコードは株式会社デンソーウェーブの登録商標です。

## 開発時のツール

モデル画像の作成に [Segno](https://github.com/heuer/segno)、動作確認に [ZXing-C++](https://github.com/zxing-cpp/zxing-cpp) と [Pillow](https://python-pillow.org/) を使用します。これらのツールは配信ページに同梱しません。
