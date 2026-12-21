# StackChan K151 で使う mio の蒸留版

音声合成を小型化する手法、教師データの作成と学習、ESP32-S3 向けの推論コードは、**あいろぐさん（ailog）** が公開した [Corvelis/chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98) がベースです。[蒸留の解説と実装](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98/training) まで公開してくださったおかげで、会話用のファームに組み込めました。ありがとうございます。

元のモデルは逆瀬川さんの [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts/tree/f1d97065f3bd87586e2af41aef24e9acc8569c95) です。公開版では標準話者の mio（スロット 1）を選び、量子化した Full を教師に、このプロジェクトで学習しました。あいろぐさんの話者モデル、キャラクター素材、コハクの学習済み重みは配布ファームに含めていません。

## 返事をどう音にするか

読みとアクセントには従来のかな入力用 chibi-yomi を使います。発音と長さが決まると、小さな全結合ネットワークが音響特徴を予測し、別に学習したモデルが声の高さを補正します。最後に 24 kHz の波形を生成します。毎回その場で全文を合成するので、旧版の文ごとの分割は使いません。

K151 では会話のたびに音声認識と合成でメモリを使い回します。エンコーダーとデコーダーをフラッシュから直接参照し、2 コアの演算用バッファは各 31,744 バイトに縮めて内蔵 RAM に置きました。次の録音の前にワーカーと作業領域を解放します。

## v0.3.0 のモデル

| 項目 | 内容 |
| --- | --- |
| 教師 | chibi-tts small、mio。元の model.safetensors の SHA-256 は `863f3fa6dce356eb328f31266a624e83976b74df57d5e5d703c78aba40eb9092` |
| 学習入力 | 上流の training/inputs の 4 ファイル。[入力と教師のハッシュ](run.json) |
| デコーダー | 20,000 ステップ中 18,500 を採用、328,512 バイト |
| 音高補正 | 7,800 ステップ中 3,600 を採用、46,592 バイト |
| student.bin | 375,104 バイト、SHA-256 `fca790197b27c8ca6ae9df888d1e93933febafb00314cf4a83e9dbe07cbd0e34` |
| エンコーダーなど | 1,873,280 バイト。別途、読みとアクセント用の重みも使います。 |

それぞれ検証スコアが最も良い時点を選択しました。上流のオプションの波形再学習は行っていません。

## ビルドと動作確認

通常の [ビルド](../../README.md#ビルドと書き込み) では `prepare.py` が v0.3.0 の配布 ZIP から必要な重みを取り出し、SHA-256 を照合します。再学習は不要です。Linux 上で C++20 と zlib の開発環境があれば、リポジトリ直下で `bash stackchan/tests/check_distilled.sh` を実行できます。配布用の 5 領域の CRC を確認し、7 文を各 2 回合成して波形の一致と音量を検査します。ESP32-S3 固有のベクトル命令やスピーカーの確認には実機が必要です。

旧版の合成経路を比較する場合は `python3 stackchan/chibi/prepare.py --legacy` を使い、アプリと 5 つの重みファイルを一緒に更新してください。

## 同じ手順で学習する

下記は Linux x86-64、F16C 対応 CPU、NVIDIA GPU、CUDA 対応の PyTorch と NumPy、C++17、zlib、11 GiB 以上の空き容量がある環境向けです。配布モデルの学習には PyTorch 2.14.0+cu130 を使用しました。[学習用パッチ](train-cuda.patch) で上流の半精度変換を F16C に変更し、教師抽出を並列化、デコーダーの学習を CUDA に移しました。環境により選ばれるステップや重みのハッシュが変わることがあります。

```sh
# リポジトリ直下から実行
root=$PWD
git clone https://github.com/Corvelis/chibi-tts-esp32.git .cache/mio-trainer
cd .cache/mio-trainer
git checkout --detach 14047c756ca01db448a321a3320fb3a3109d1e98
git apply "$root/stackchan/chibi/student/train-cuda.patch"
python3 -m pip install -r requirements.txt
python3 tools/prepare.py --base-only
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python3 training/run.py --out work/mio
head -c 1873280 work/tts.raw > work/mio/encoder.bin
cd "$root"
python3 stackchan/chibi/prepare.py --student-dir .cache/mio-trainer/work/mio
```

## ライセンス

[上流の LICENSE](LICENSE) と [NOTICE](NOTICE) を収録しています。移植コード、変更したファイル、学習用パッチには Apache-2.0 が適用されます。NOTICE のうち、あいろぐさんの話者・描画・フォントの記載は元プロジェクトについての説明です。音声合成の原実装は [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)（Copyright 2026 Sakasegawa）、その原型は Muhammed Nazeem さんの [tiny-voca](https://github.com/n4ze3m/tiny-voca) です。
