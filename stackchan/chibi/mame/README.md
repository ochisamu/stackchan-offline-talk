# スタックチャンで mame-tts と chibi-tts を組み合わせる

[shunmoridev さんの mame-tts](https://github.com/shunmoridev/mame-tts) のエンコーダーを、[あいろぐさんの chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32) を基にしたデコーダーに接続しました。StackChan K151 の ESP32-S3 上で、日本語の返事をその場で合成します。

[配布ファーム v0.9.0](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.9.0) は公開話者 **mio** を使います。ZIP 内の 210000.bin は再蒸留済みのエンコーダーです。[通常のビルド手順](../../README.md)では学習を省略できます。動画の試作音声の重みや録音、学習用の会話は含みません。

## 実機での比較

同じ12文を各方式で2回ずつ合成。時間は全文の合成にかかった平均で、聞き取りと対話モデル、スピーカーの再生時間は除きます。RTF は合成にかかった合計時間を、生成した音声の合計時間で割った値です。

| K151 で動かした構成 | 音響モデルの重み | エンコードと継続長 | デコード | 全文合成 | RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 従来の chibi-tts 蒸留版 | 2,248,384 B | 134.2 ms | 92.1 ms | 477 ms | 0.196 |
| mame-tts 移植版 | 432,956 B | 38.1 ms | 626.3 ms | 932 ms | 0.360 |
| ハイブリッド版 | 844,944 B | 39.8 ms | 92.2 ms | 385 ms | 0.158 |

全文合成には準備と波形合成も含みます。従来版の値はハイブリッド版と対で測った回です。移植版と対で測った回は478 msでした。動画と同じ実験時の値で、ブラウザ版や他の音声での性能を示すものではありません。

**公式の約634 KB と、表の約433 kB の違い**　[公式の内訳](https://github.com/shunmoridev/mame-tts#model-size) は日英の読み処理、音響モデル、推論、波形合成の合計です。公式配布の音響モデル単体は201,735 B。表では共通の読みと波形合成を除き、実機用に展開した音響モデルの重みだけを数えました。今回の移植では行列を int8、スケールなどを float32 にして格納しました。ハイブリッド版の内訳は469,840 B と375,104 Bです。

## 実装のポイント

- [encoder.inc](encoder.inc) の入力は音素、ピッチ、文頭と文末からの距離、句末の情報です。畳み込みは左右の文脈を参照し、行を2コアで分担します。
- [train.py](train.py) では最初に2個のブロックを2周し、次に4個を独立に学習します。従来版から音素の長さと中間表現を学び、固定したデコーダーを通した音響特徴の差も損失に加えます。144次元から192次元へ変換して従来のデコーダーにつなぎます。
- [pack.py](pack.py) は行列を出力チャネルごとに量子化し、[layout.inc](layout.inc) のオフセット順に書き出します。[合成処理](../student/tts.cpp) は作業領域を分割し、処理が終わったバッファを波形生成や PCM に再利用します。

## 配布した mio 版

mame-tts の公開音響モデルを初期値にして、v0.8.1 の mio から音素長と中間表現を取り出しました。39,654 文で学習し、512 文で検証しました。v0.8.1 から更新する場合は、[アプリと 210000.bin を同時に書き込みます](../../FIRMWARE_RELEASE.md)。次の学習手順では教師に旧版の 210000.bin を使うため、v0.8.1 の ZIP が必要です。

## PC で試す

Linux、Bash、C++20、zlib 開発用ヘッダー、Python 3、NumPy、PyTorch を使用。学習は BF16 と CUDA Graphs を使える NVIDIA GPU が必要です。リポジトリのルートから始めます。[ビルド手順](../../README.md) に沿って v0.8.1 の[配布 ZIP](https://github.com/ochisamu/stackchan-offline-talk/releases/download/v0.8.1/stackchan-k151-offline-talk-v0.8.1.zip) を .cache/teacher-081.zip に保存してください。

```bash
root=$PWD
tools="$root/stackchan/chibi/mame"
mkdir -p .cache/mame-mio
cd .cache/mame-mio
unzip -n ../teacher-081.zip 210000.bin e10000.bin 9b0000.bin
# ホスト版では、移動前のアドレスがファイル名になる
cp e10000.bin 833000.bin
git clone https://github.com/shunmoridev/mame-tts.git upstream
git -C upstream checkout --detach df103c0fbfa4c4c5faf68404fb35f94f49831b5c
cp upstream/models/chibi-tts-looped-cnn.bin best.bin
bash "$tools/host.sh" baseline
printf 'きょうもよろしくね。\n' | ./baseline > baseline.pcm
```

次は学習用に利用できる、ひらがなと句読点の短文を1行1文で corpus.txt に用意します。評価文は分けておきます。64音素を超える文や処理できない文は使いません。動画では39,656文で学習し511文で検証しました。この公開スクリプトでは重複する音素列をまとめ、約2%を検証用に取り分けます（最大512件）。

```bash
set -eo pipefail
bash "$tools/host.sh" teacher
./teacher < corpus.txt | python3 "$tools/prepare.py"
python3 "$tools/train.py" shared 17000
python3 "$tools/train.py" tuned 9500 shared.pt
python3 "$tools/train.py" audio 10500 tuned.pt
python3 "$tools/train.py" pos 12000 audio.pt
mkdir -p hybrid
python3 "$tools/pack.py" pos.pt hybrid/210000.bin
cp 833000.bin 9b0000.bin hybrid/
cd hybrid
bash "$tools/host.sh" hybrid
printf 'きょうもよろしくね。\n' | ./hybrid > hybrid.pcm
ffplay -nodisp -autoexit -ar 24000 -ac 1 -f s16le hybrid.pcm
```

少量のデータで処理経路だけを確かめるなら、各ステップ数を2に変更できます。短時間の試験では音質を評価できません。学習には公開の mame-tts 重みを初期値として使い、教師の音声特性に合わせます。動画では事前に同じ話者に合わせた初期値を使いました。

## ESP32-S3 向けビルド

[標準のビルド手順](../../README.md) でサブモジュールと .cache/host-only.bin を準備し、ESP-IDF 5.5.4 の環境で実行します。

```bash
cd "$root"
idf.py -C stackchan -B "$PWD/.cache/build-mame" \
  -DK151_LEXIBIT=ON \
  -DK151_STREAM_MODEL:FILEPATH="$PWD/.cache/host-only.bin" \
  -DK151_MAME_ENCODER:FILEPATH="$PWD/.cache/mame-mio/hybrid/210000.bin" build
```

K151_MAME_ENCODER の指定でハイブリッド版になります。アプリはエンコーダーの長さと CRC32 を照合します。0x10000 のアプリと 0x210000 のエンコーダーは同じビルドの組で使います。デコーダーと読みの領域は v0.8.1 の mio 用のままです。戻す場合も両方を復元してください。**host-only.bin はビルド専用で、書き込むと他の領域が壊れます。** 標準版は別のビルドディレクトリで K151_MAME_ENCODER を省略します。

## クレジット

- [mame-tts](https://github.com/shunmoridev/mame-tts) © 2026 shunmoridev。畳み込み構造を参考に、位置特徴、射影、固定デコーダーとの再蒸留を追加しました。
- [chibi-tts](https://github.com/simulacra-inc/chibi-tts) ／ [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) ／ [あいろぐさんの chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32)
- [sizumita さんの LexiBit-Yomi](https://huggingface.co/sizumita/lexibit-yomi)
- 動画の試作音声の学習データ：あみたろの声素材工房（https://amitaro.net/）

コードの出典と変更点は [NOTICE](../../../NOTICE)、ライセンスは [Apache-2.0](../../../LICENSE) を参照してください。外部から用意するモデルやデータにはそれぞれの条件が適用されます。
