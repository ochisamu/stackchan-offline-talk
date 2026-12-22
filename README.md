# スタックチャンと話そう

> このブランチは [K151 向け chibi-asr 実験版](stackchan/asr_s3/README.md) です。以下は公開版の説明です。実験版はフラッシュ配置が異なるため、ビルドと書き込みにはリンク先の手順を参照してください。

頭にそっと触れて「こんにちは」。スタックチャンがこちらを向いて、日本語で返事をします。M5Stack StackChan K151 の内蔵マイクとスピーカーを使い、聞き取りから返事の生成、読み上げまで ESP32-S3 上で動きます。書き込みが済めば、Wi-Fi・APIキー・PCは不要です。

[![頭をタップしてからスタックチャンが返事をするまでの実機GIF](media/stackchan-conversation.gif)](https://ochisamu.github.io/stackchan-offline-talk/)

[▶ 音付き実機デモを再生（12秒）](https://ochisamu.github.io/stackchan-offline-talk/)　「こんにちは」と話しかけると、スタックチャンが「こんにちは。きょうもよろしくね」と返します。

## v0.4.0 で返事が速くなりました

[![スタックチャンの返事。蒸留から1秒切りまでの高速化を動画で見る](media/stackchan-distill-094.jpg)](https://ochisamu.github.io/stackchan-offline-talk/quick.html)

[▶ chibi-tts の蒸留から1秒切りまで。実機で合成した mio の声付き（55秒）](https://ochisamu.github.io/stackchan-offline-talk/quick.html) ｜ [MP4](media/stackchan-distill-094.mp4) ｜ [ファーム v0.4.0](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.4.0)

「今日は疲れました」と聞くと「おつかれさま。少し休もうね」。K151 に同じテスト音声を流したところ、**発話終了の判定から、返事の音声が再生キューに入るまで平均 938 ms**（5回、932〜948 ms）でした。話し終わりを確かめる無音区間（640 ms）とスピーカーの出力遅延は含みません。

LexiBit-Yomi Fast から、かなのアクセントと区切りを決める部分を小型化しました。空いた領域を使って返答の候補をまとめて検証し、無音を待つ間にも音声認識を進めます。この返事は 2.688 秒分の音声を平均 513 ms で合成しました（RTF 0.191）。[実測値と測定条件](stackchan/chibi/lexibit/)

## mio の蒸留

**あいろぐさん（ailog）** の [chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98) から、[蒸留の手法と学習コード](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98/training)、ESP32-S3 向けの推論処理を使わせていただきました。 ありがとうございます！

標準話者の **mio** を教師に、小さなデコーダーと声の高さを補正するモデルを学習しました。返事が決まるたびに、スタックチャンがその場で全文を合成します。[学習手順と K151 向けの変更点](stackchan/chibi/student/) ｜ [ファームを入れる](#実機で使う)

## スタックチャンの返事が速くなるまで（chibi-tts 開発版）

[![「おなかがすいた」に答えるスタックチャン。クリックで高速化の過程と実機デモを再生](media/stackchan-chibi-speed.jpg)](https://ochisamu.github.io/stackchan-offline-talk/speed.html)

[▶ 高速化の過程と実機デモを見る（60秒・音声付き）](https://ochisamu.github.io/stackchan-offline-talk/speed.html) ｜ [実機の会話だけ見る（22秒・音声と日本語字幕付き）](https://ochisamu.github.io/stackchan-offline-talk/chibi.html)

「おなかがすいたんだね。ごはんにしよう。」の2文を最後まで合成する時間が、**293.92秒から4.10秒**になりました。同じスタックチャンで7つの開発版を測り、ESP32-S3の2つのコアや内蔵メモリをどう使ったか、6段階に分けて紹介します。

この動画は蒸留導入前の開発記録です。動画の声は追加学習したコハクです。**配布版の声は chibi-tts 標準の mio** です。[音声合成のソースと実測記録](stackchan/chibi/)・[旧版の分割合成](stackchan/chibi/SENTENCE.md)

## 実機で使う

1. [K151 用ファーム v0.4.0（ZIP）](https://github.com/ochisamu/stackchan-offline-talk/releases/download/v0.4.0/stackchan-k151-offline-talk-v0.4.0.zip) をダウンロードし、展開します。会話に必要なモデルはすべて同梱しています。
2. K151をUSBで接続して、元のファームをバックアップします。
3. [書き込み手順](stackchan/FIRMWARE_RELEASE.md)に従い、8ファイルをまとめて書き込みます。v0.3.0 以前からの更新も同じ手順です。
4. 頭か画面を軽くタップし、左右のLEDが点いたら話しかけてください。話し終わると自動で聞き取りを終え、表情と首を動かしながら返事を読み上げます。

返事のあとは少しの間、そのまま続けて話せます。待ち受けで顔を長押しすると音量と話速を選べます。操作せずに60秒経つと画面が消え、タップすると目を覚まします。[詳しい操作とUSBコマンド](stackchan/README.md)

## 本体の中で動くもの

| 役割 | 実装 |
| --- | --- |
| 声の検出 | WebRTC VAD（libfvad）。発話直前の音も保持します。 |
| 日本語の聞き取り | Ralomi W16A16。複数のかな候補から読みを選びます。 |
| 返事の生成 | 約291万パラメータの日本語対話モデルv5。操作案内などは端末内の知識表も使います。 |
| 読み上げ | chibi-tts（mio、蒸留版）と LexiBit-Yomi Fast から蒸留したかな用のモデル。 |

短いやりとりを想定した実験用ファームです。似た音の名前や長い文は聞き違えることがあり、返事が文脈から外れることもあります。[対話モデルの評価と実際の誤答例](stackchan/training/corrections/RESULTS.md)

## ソースからビルド

ESP-IDF **5.5.4** の環境で実行してください。初回のビルドには依存ファイルを取得するためインターネット接続が必要です。

```sh
git clone --recurse-submodules https://github.com/ochisamu/stackchan-offline-talk.git
cd stackchan-offline-talk
python3 tools/fetch_ralomi.py
idf.py -C stackchan -B "$PWD/.cache/build" -DK151_LEXIBIT=ON build
```

本体のコードは [stackchan/main](stackchan/main)、音声認識は [ralomi](ralomi)、対話モデルの追加学習は [stackchan/training](stackchan/training) にあります。

## ライセンスと音声クレジット

sizumita さんの [LexiBit-Yomi Fast](https://huggingface.co/sizumita/lexibit-yomi) から蒸留した重みと字幕の音高・区切りラベルは [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) です。[出典・変更点](licenses/LexiBit-Yomi.md) ｜ [原著者の NOTICE](licenses/LexiBit-Yomi-NOTICE.txt)

音声合成には、逆瀬川さんの [chibi-tts](https://github.com/simulacra-inc/chibi-tts) と、あいろぐさんの [chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98) を使用しています。移植部分は [Apache-2.0](stackchan/chibi/student/LICENSE) です。[原著者の NOTICE](stackchan/chibi/student/NOTICE) ｜ [変更内容とモデルの出典](stackchan/chibi/student/)

認識候補の採点に使う統計表は、[Google FLEURS](https://huggingface.co/datasets/google/fleurs) の日本語版を加工したものです。[出典と加工内容（CC BY 4.0）](licenses/FLEURS.md)

オリジナルのソースコードはMIT、同梱するRalomiはApache-2.0、対話モデルv5と内蔵のBPE語彙はCC BY-SA 4.0です。v5の学習には山下紗苗ほかによるRealPersonaChat等を使用しました。ファームに含まれる第三者のライセンス本文と著作権表示は配布ZIPの `licenses/` に収録しています。[コードのライセンス](LICENSE)・[対話モデルの作者・学習元・加工内容](stackchan/training/SLM-LICENSE.md)・[Ralomi](https://huggingface.co/ayousanz/ralomi)

[旧版 v0.1.0](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.1.0) の sanoTTS-jp 標準音声には、フリー素材キャラクター「つくよみちゃん」（© Rei Yumesaki）の音声データが使用されています（つくよみちゃんコーパス、CV：夢前黎）。この声を含む会話の録画・録音の公開、および出力音声から作った音声合成ソフトやその出力音声の公開はできません。[音声の利用条件](licenses/VOICE_TERMS.md)・[つくよみちゃんコーパス](https://tyc.rei-yumesaki.net/material/corpus/)

[chibi-tts・chibi-yomi・chibi-runtime の出典と変更点](licenses/chibi-NOTICE.md)（Apache-2.0）

動画のコハク音声の追加学習についてのクレジットは以下のとおりです。コハク版は本プロジェクトで制作したもので、あみたろ氏本人の制作物ではありません。コハクの音声モデルは配布していません。[動画の音声について](stackchan/chibi/README.md#音声の帰属)

**学習データ：あみたろの声素材工房（https://amitaro.net/）**
