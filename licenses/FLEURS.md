# かなの候補を採点するための統計表

[Google FLEURS](https://huggingface.co/datasets/google/fleurs)（Conneau ほか、2022年）の日本語版を使用しました。配布元のライセンスは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) です。[使用した版](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data/ja_jp)・[論文](https://arxiv.org/abs/2205.12446)

[統計表](../ralomi/mora_prior.inc) はこのプロジェクトで加工したものです。学習用の文章から重複と評価用の文を除き、読みを自動生成しました。1,244文に出てくるモーラ（拍）の並びを集計し、頻度が低い組み合わせを補正して整数の重みに変換しました。統計表は CC BY 4.0 で配布します。音声や文そのものは収録していません。

## 表の再生成

使用版の `train-00000-of-00001.parquet` と `validation-00000-of-00001.parquet` を同じディレクトリに保存します。Ralomiの語彙を取得済みのリポジトリで次を実行します。Python 3.12、pyarrow 21.0.0、pyopenjtalk-plus 0.4.1.post11、SudachiDict-core 20261015 を使用しました。

```sh
python3 tools/build_mora_prior.py \
    "$FLEURS_JA/train-00000-of-00001.parquet" \
    "$FLEURS_JA/validation-00000-of-00001.parquet"
```

`FLEURS_JA` は保存先のディレクトリを指します。入力ファイルの SHA-256 を確認してから表を作ります。通常のファームビルドでは生成済みの表を使えます。
