# K151 の音声認識モデルと推論コード

- [chibi-asr の事前学習済みモデル](https://huggingface.co/simulacra-inc/chibi-asr/tree/bee9f64dd4298ae1edae0ddcab22ff058512387f) と [学習コード](https://github.com/simulacra-inc/chibi-asr/tree/dc7c40d7f9cf8944f592e74a3b016e8479cb682c) は simulacra-inc によるものです（Apache-2.0）。
- C++ 推論コードは nnn112358 さんの [Chibi-ASR_for_M5CoreP4X](https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X/tree/0791c69cd3af99a097663225aafb1f4513183bd4) をもとにしています（Apache-2.0）。[ライセンス全文](https://github.com/ochisamu/stackchan-offline-talk/blob/v0.7.0/stackchan/asr_s3/LICENSE) を配布 ZIP にも収録しています。
- v0.7.0 は元の chibi-asr の12層とかなCTCを使用します。ESP32-S3用にエンコーダー内の96行列を3ビット、前処理の2行列を4ビットに量子化しました。推論時の展開、2コアでの行列演算、録音中の先読み、かなの探索を変更し、モデルを 3e0000.bin、410000.bin、a50000.bin、ea0000.bin に分割しました。[実装の詳細](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.7.0/stackchan/asr_s3/distill/FULL12.md)

## v0.6.0 で使った旧モデル

- 本プロジェクトで ESP32-S3 向けに、エンコーダーの前半6層とかな CTC 出力を取り出し、重みの4ビット量子化、2コアでの演算、録音中の先読み、かな候補の再判定を実装しました。旧版の duo20.bin には20フレーム単位で処理する蒸留4層モデルと6層モデルを、一部の重みを共有して収録しています。
- 蒸留に [Google FLEURS 日本語版](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data/ja_jp)（[Conneau ほか、2022年](https://arxiv.org/abs/2205.12446)、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）の学習用音声2,291件と、学習用テキストから pyopenjtalk で合成した850件を使いました。無音等を除き、教師の出力を使って学習しました。元の音声とテキストは配布していません。[学習手順と変更履歴](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.7.0/stackchan/asr_s3/distill)
