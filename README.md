# スタックチャンと話そう

頭にそっと触れて「こんにちは」。スタックチャンがこちらを向いて、日本語で返事をします。M5Stack StackChan K151 の内蔵マイクとスピーカーを使い、聞き取りから返事の生成、読み上げまで ESP32-S3 上で動きます。書き込みが済めば、Wi-Fi・APIキー・PCは不要です。

[![頭をタップしてからスタックチャンが返事をするまでの実機GIF](media/stackchan-conversation.gif)](https://ochisamu.github.io/stackchan-offline-talk/)

[▶ 音付き実機デモを再生（12秒）](https://ochisamu.github.io/stackchan-offline-talk/)　「こんにちは」と話しかけると、スタックチャンが「こんにちは。きょうもよろしくね」と返します。

## スタックチャンの返事が速くなるまで（chibi-tts 開発版）

[![「おなかがすいた」に答えるスタックチャン。クリックで高速化の過程と実機デモを再生](media/stackchan-chibi-speed.jpg)](https://ochisamu.github.io/stackchan-offline-talk/speed.html)

[▶ 高速化の過程と実機デモを見る（60秒・音声付き）](https://ochisamu.github.io/stackchan-offline-talk/speed.html) ｜ [実機の会話だけ見る（22秒・音声と日本語字幕付き）](https://ochisamu.github.io/stackchan-offline-talk/chibi.html)

「おなかがすいたんだね。ごはんにしよう。」の2文を最後まで合成する時間が、**293.92秒から4.10秒**になりました。同じスタックチャンで7つの開発版を測り、ESP32-S3の2つのコアや内蔵メモリをどう使ったか、6段階に分けて紹介します。

動画は chibi-tts を使った開発版です。以下で案内する配布版は sanoTTS-jp を使っています。

## 実機で使う

1. [最新リリース](https://github.com/ochisamu/stackchan-offline-talk/releases/latest)の **Assets** からファームのZIPをダウンロードし、展開します。ファーム本体、音声認識モデル、対話モデルv5、書き込み手順が入っています。
2. 初回は [sanoTTS-jp v1.0.0 公式リリース](https://github.com/ayutaz/sanoTTS-jp/releases/tag/v1.0.0)から標準音声の `saanotts-jp-v4-int8.bin` を取得し、展開先に置きます。[音声モデルの利用条件](https://github.com/ayutaz/sanoTTS-jp/blob/v1.0.0/LICENSE-MODEL.md)
3. K151をUSBで接続し、元のファームをバックアップしてから書き込みます。すでに同じパーティション配置とモデルを使用している場合はアプリだけを更新できます。[初回導入・更新のコマンド](stackchan/FIRMWARE_RELEASE.md)
4. 頭か画面を軽くタップし、左右のLEDが点いたら話しかけてください。話し終わると自動で聞き取りを終え、表情と首を動かしながら返事を読み上げます。

返事のあとは少しの間、そのまま続けて話せます。待ち受けで顔を長押しすると音量と話速を選べます。操作せずに60秒経つと画面が消え、タップすると目を覚まします。[詳しい操作とUSBコマンド](stackchan/README.md)

## 本体の中で動くもの

| 役割 | 実装 |
| --- | --- |
| 声の検出 | WebRTC VAD（libfvad）。発話直前の音も保持します。 |
| 日本語の聞き取り | Ralomi W16A16。複数のかな候補から読みを選びます。 |
| 返事の生成 | 約291万パラメータの日本語対話モデルv5。操作案内などは端末内の知識表も使います。 |
| 読み上げ | sanoTTS-jp v4 INT8。マイクとスピーカーは本体内蔵です。 |

短いやりとりを想定した実験用ファームです。似た音の名前や長い文は聞き違えることがあり、返事が文脈から外れることもあります。[対話モデルの評価と実際の誤答例](stackchan/training/corrections/RESULTS.md)

## ソースからビルド

ESP-IDF **5.5.4** の環境で実行してください。初回のビルドには依存ファイルを取得するためインターネット接続が必要です。

```sh
git clone --recurse-submodules https://github.com/ochisamu/stackchan-offline-talk.git
cd stackchan-offline-talk
python3 tools/fetch_ralomi.py
idf.py -C stackchan -B "$PWD/.cache/build" build
```

本体のコードは [stackchan/main](stackchan/main)、音声認識は [ralomi](ralomi)、対話モデルの追加学習は [stackchan/training](stackchan/training) にあります。

## ライセンスと音声クレジット

オリジナルのソースコードはMIT、同梱するRalomiはApache-2.0、対話モデルv5と内蔵のBPE語彙はCC BY-SA 4.0です。v5の学習には山下紗苗ほかによるRealPersonaChat等を使用しました。ファームに含まれる第三者のライセンス本文と著作権表示は配布ZIPの `licenses/` に収録しています。[コードのライセンス](LICENSE)・[対話モデルの作者・学習元・加工内容](stackchan/training/SLM-LICENSE.md)・[Ralomi](https://huggingface.co/ayousanz/ralomi)

スタックチャンの標準音声には、フリー素材キャラクター「つくよみちゃん」（© Rei Yumesaki）の音声データが使用されています（つくよみちゃんコーパス、CV：夢前黎）。この声を含む会話の録画・録音の公開、および出力音声から作った音声合成ソフトやその出力音声の公開はできません。[音声の利用条件](licenses/VOICE_TERMS.md)・[つくよみちゃんコーパス](https://tyc.rei-yumesaki.net/material/corpus/)

コハク音声の追加学習についてのクレジットは以下のとおりです。コハク版は本プロジェクトで制作したもので、あみたろ氏本人の制作物ではありません。音声モデルは別途導入です。[コハク版の学習方法](stackchan/voice/kohaku/README.md)

**学習データ：あみたろの声素材工房（https://amitaro.net/）**
