# Koyori-TTS Nano v2.0 / Koyori

- 話者IDは koyori。Irodori-TTSによって設計した合成話者です。
- A34、122,599パラメータ、34,000更新。教師はLarge C。主要行列を行単位でINT8に量子化し、C++のヘッダーに変換しました。
- [モデル本体](model/a34_weights.h) とそれを含むファームウェアのモデル部分には [Koyori Model License 2.0](../../LICENSE-model.md) および [Koyori Voice Terms 1.0](NOTICE.md) を適用します。
- 学習にはROHAN 3,930文と追加のTatoeba 14,000文を使用しました。[追加文の帰属一覧](tatoeba.tsv)と[第三者の表示](../../THIRD_PARTY_NOTICES.md)を参照してください。
- 蒸留では開発時の Large C から音素長、中間表現、音響制御量を取得しました。ROHAN の区間では Irodori-TTS 由来の学習用波形とのスペクトル誤差も使用しました。追加の Tatoeba 文には教師の内部出力を使用しました。配布物に教師モデル、学習用波形、原文コーパスは含みません。
- 読み・アクセントには推定誤りがあります。Arduino 版の漢字入力には事前の読み変換が必要です。ブラウザ版には読み推定器が付属します。1回の合成は無音を含む64音素までです。
