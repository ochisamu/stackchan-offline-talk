# スタックチャンと話そう

M5Stack StackChan K151（ESP32-S3）だけで日本語の会話ができます。声を聞き取り、返事を考え、読み上げるところまで本体で動きます。Wi-Fi は不要です。

[![「スタックちゃん、面白いこと教えて」と話しかけたときの実機映像。クリックで音付きの紹介動画を再生](media/stackchan-offline-0100.gif)](https://ochisamu.github.io/stackchan-offline-talk/kome.html)

**[▶ v0.10.0 の紹介動画を見る（音声付き・52.5秒）](https://ochisamu.github.io/stackchan-offline-talk/kome.html)** ｜ [声を聴き比べる](https://ochisamu.github.io/stackchan-offline-talk/kome.html#voice) ｜ [Web版の会話を見る](https://ochisamu.github.io/stackchan-offline-talk/kome.html#web)

実機でのやりとりは待ち時間も含めて等速です。後半はブラウザで「面接が不安」と話したあと、「うん、お願い」だけで話が続くか試しています。

**[ファーム v0.10.0 をダウンロード（mio・ZIP）](https://github.com/ochisamu/stackchan-offline-talk/releases/download/v0.10.0/stackchan-k151-offline-talk-v0.10.0.zip)** ｜ [書き込み手順](stackchan/FIRMWARE_RELEASE.md) ｜ [ブラウザで話してみる](https://ochisamu.github.io/stackchan-offline-talk/demo/)

**旧版から更新する場合も、ZIP 直下の16ファイルを一緒に書き込んでください。** モデルの配置が変わりました。

## v0.10.0 で変わったこと

- 「スタックちゃん」と声をかけて会話を始められます。周囲の音が続くときの話し終わりの判定も見直しました。
- 読み上げには [kome-tts](https://github.com/satoru-net/kome-tts) の kome-30k を採用し、chibi-tts の標準話者 **mio** を教師に再学習しました。音響モデルは 844,944 バイトから 97,952 バイトになりました。
- 返事の生成に使う重みを話題に合わせて切り替えます。総パラメータ数は v0.9.0 の約297万から約684万へ。96の話題について453例を追加学習し、直前のやり取りを最長60秒引き継ぎます。

[スタックチャンの部屋](https://ochisamu.github.io/stackchan-offline-talk/demo/)では、実機がなくてもマイクや文字入力で試せます。Web 版で呼びかけを使うときは耳のボタンを押してください。

## 以前の実機デモ（タップで開始）

[![頭をタップしてからスタックチャンが返事をするまでの実機GIF](media/stackchan-conversation.gif)](https://ochisamu.github.io/stackchan-offline-talk/)

[▶ 音付き実機デモを再生（12秒）](https://ochisamu.github.io/stackchan-offline-talk/)　「こんにちは」と話しかけると、スタックチャンが「こんにちは。きょうもよろしくね」と返します。

## v0.9.0 の音声合成（mame-tts と chibi-tts）

[![スタックチャンの実機映像と、ハイブリッド版のサイズ・合成時間の比較。タップして音付き動画を再生](media/stackchan-mame-hybrid-090.gif)](https://ochisamu.github.io/stackchan-offline-talk/mame.html)

[▶ 音付き動画を再生（50秒）](https://ochisamu.github.io/stackchan-offline-talk/mame.html) ｜ [20秒から3方式を聴き比べる](https://ochisamu.github.io/stackchan-offline-talk/mame.html#listen) ｜ [日本語字幕](media/stackchan-mame-hybrid-090.vtt)

「歩けないけど、首は動くよ。」同じセリフを、chibi-tts 蒸留版、mame-tts 移植版、ハイブリッド版の順に聴き比べられます。

[shunmoridev さんの mame-tts](https://github.com/shunmoridev/mame-tts) のエンコーダーと、[あいろぐさんの蒸留版](https://github.com/Corvelis/chibi-tts-esp32)を基にしたデコーダーを組み合わせました。動画の試作版では、従来版に比べて音響モデルの重みが **2,248 kB → 845 kB** に、平均合成時間が **477 ms → 385 ms** になりました。合成時間は ESP32-S3 で同じ12文を各2回測った平均です。

配布版 v0.9.0 は同じ構成を **mio** で再学習しています。[3方式の実測値・再蒸留のコード・ビルド手順](stackchan/chibi/mame/README.md)

## 12層の chibi-asr で会話してみた（69秒）

[![スタックチャンに「おなかがすきました」と話しかけたときの返事。動画を再生](media/stackchan-voice-070.jpg)](https://raw.githubusercontent.com/ochisamu/stackchan-offline-talk/main/media/stackchan-voice-070.mp4)

[▶ 音付きで再生](https://raw.githubusercontent.com/ochisamu/stackchan-offline-talk/main/media/stackchan-voice-070.mp4) ｜ [日本語字幕（WebVTT）](media/stackchan-voice-070.vtt) ｜ [前回の動画（v0.6.0）](https://raw.githubusercontent.com/ochisamu/stackchan-offline-talk/v0.6.0/media/stackchan-voice-060.mp4)

冒頭は v0.7.0 の実機で「おなかがすきました」と話しかけた場面です。11.5秒から、今聞いた返事をどうやって速く合成したかを紹介します。28.5秒からは、chibi-asr の12層を ESP32-S3 に載せた方法を実際の重みとフラッシュ配置で図解します。55秒からはもう一度、実機の会話です。いずれも返事を待つ間を含めて等速です。

| 実演 | スタックチャンの返事 | 言い終わりから返事の第一声まで |
| --- | --- | ---: |
| おなかがすきました | おなかがすいたんだね。ごはんにしよう。 | 約4.0秒 |
| あなたのお名前は？ | スタックチャンだよ。よろしくね。 | 約3.6秒 |

時間は動画の音声から測った各1回の値です。前半の **4.10秒 → 1.09秒 → 0.60秒** は「おなかがすいたんだね。ごはんにしよう。」の2文を音声合成する時間で、聞き取りや返事の生成は含みません。動画の声はコハク、配布ファームの声は mio です。

## v0.8.0 の変更点

「大丈夫だと思ったけど、頭が痛くなってきた」と入力すると、開発途中のモデルは「よかった。ほっとしたよ」と返していました。今回のモデルは「だいじょうぶ。むりしないでね」と返します。

- **返事の生成**　[Meguru-30M](https://huggingface.co/alfredplpl/Meguru-30M) の重みを共有する設計を参考に、入力の末尾で同じ層を最大4回追加で通します。何回通すかはモデルが決めます。[追加学習の手順と、まだ間違える例](stackchan/training/conversation11/)
- **読み上げ**　音声合成の上限を約4.05秒から約6.14秒に延ばしました。配布版の声は引き続き mio です。

## v0.7.0 の変更点

- **聞き取り**　chibi-asr の12層のエンコーダーとかな出力（CTC）を使い、漢字かな交じりの文を生成するデコーダーを省きました。エンコーダー内の96個の行列を行ごとに3ビットに量子化し、128個の重みを48バイトに格納します。約8.29 MBの認識モデルをフラッシュの空き領域4か所に分け、起動時に64 KiB単位でひと続きにマッピングします。[仕組みと評価](stackchan/asr_s3/distill/FULL12.md)
- **話し終わり**　背景音が続いたり、小さな物音が入ったりして録音が延びる現象を軽減しました。認識中は視線と画面下の3つの点が動きます。[実機での比較](stackchan/asr_s3/distill/ENDPOINT12.md)
- **夜のあいさつ**　「こんばんは」に「こんにちは」と返していたので、[対話モデルを追加学習](stackchan/training/conversation8/)しました。話す直前に声を合成する仕組みと、配布版の話者 mio は従来どおりです。

### 音声認識の仕組み

録音中に先読みし、声が途切れて280 msで認識の候補を計算します。少し間を置いて話が続いたら、途中の候補を捨てて続きを含めます。周囲が騒がしいときは、声と背景音の音量差も使って発話の終わりを判断します。長い文では、前の版より返事を待つことがあります。[12層版の実装と実測](stackchan/asr_s3/distill/FULL12.md)

頭か顔をタップするたびに1往復だけ話します。v0.6.0 以前とは音声認識モデルの配置が異なります。

## 旧版 v0.4.0 の開発記録（Ralomi 使用）

[![スタックチャンの返事。蒸留から1秒切りまでの高速化を動画で見る](media/stackchan-distill-094.jpg)](https://ochisamu.github.io/stackchan-offline-talk/quick.html)

[▶ chibi-tts の蒸留から1秒切りまで。実機で合成した mio の声付き（55秒）](https://ochisamu.github.io/stackchan-offline-talk/quick.html) ｜ [MP4](media/stackchan-distill-094.mp4) ｜ [ファーム v0.4.0](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.4.0)

「今日は疲れました」と聞くと「おつかれさま。少し休もうね」。K151 に同じテスト音声を流したところ、**発話終了の判定から、返事の音声が再生キューに入るまで平均 938 ms**（5回、932〜948 ms）でした。話し終わりを確かめる無音区間（640 ms）とスピーカーの出力遅延は含みません。

LexiBit-Yomi Fast から、かなのアクセントと区切りを決める部分を小型化しました。空いた領域を使って返答の候補をまとめて検証し、無音を待つ間にも音声認識を進めます。この返事は 2.688 秒分の音声を平均 513 ms で合成しました（RTF 0.191）。[実測値と測定条件](stackchan/chibi/lexibit/)

## 旧版での mio の蒸留

**あいろぐさん（ailog）** の [chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98) から、[蒸留の手法と学習コード](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98/training)、ESP32-S3 向けの推論処理を使わせていただきました。 ありがとうございます！

標準話者の **mio** を教師に、小さなデコーダーと声の高さを補正するモデルを学習しました。返事が決まるたびに、スタックチャンがその場で全文を合成します。[学習手順と K151 向けの変更点](stackchan/chibi/student/) ｜ [ファームを入れる](#実機で使う)

## スタックチャンの返事が速くなるまで（chibi-tts 開発版）

[![「おなかがすいた」に答えるスタックチャン。クリックで高速化の過程と実機デモを再生](media/stackchan-chibi-speed.jpg)](https://ochisamu.github.io/stackchan-offline-talk/speed.html)

[▶ 高速化の過程と実機デモを見る（60秒・音声付き）](https://ochisamu.github.io/stackchan-offline-talk/speed.html) ｜ [実機の会話だけ見る（22秒・音声と日本語字幕付き）](https://ochisamu.github.io/stackchan-offline-talk/chibi.html)

「おなかがすいたんだね。ごはんにしよう。」の2文を最後まで合成する時間が、**293.92秒から4.10秒**になりました。同じスタックチャンで7つの開発版を測り、ESP32-S3の2つのコアや内蔵メモリをどう使ったか、6段階に分けて紹介します。

この動画は蒸留導入前の開発記録です。動画の声は追加学習したコハクです。**配布版の声は chibi-tts 標準の mio** です。[音声合成のソースと実測記録](stackchan/chibi/)・[旧版の分割合成](stackchan/chibi/SENTENCE.md)

## 実機で使う

1. [K151 用ファーム v0.10.0](https://github.com/ochisamu/stackchan-offline-talk/releases/download/v0.10.0/stackchan-k151-offline-talk-v0.10.0.zip) を展開し、元のフラッシュをバックアップします。
2. [書き込み手順](stackchan/FIRMWARE_RELEASE.md)で16ファイルを書き込みます。アプリ単体での更新はできません。
3. 起動したら「スタックちゃん」と呼び、LED が点いたら話しかけてください。

| モード | 聞き取りを始めるタイミング |
| --- | --- |
| **WAKE**（初期設定） | 「スタックちゃん」と呼ぶと、1回分の発話を待ちます。頭や画面のタップでも始められます。 |
| **TALK** | 呼びかけかタップで始め、返事のあとに続きの発話を待ちます。 |
| **TAP** | 頭や画面をタップしたときだけ聞き取ります。 |

顔を長押しして設定を開き、左下のモード名をタップすると切り替わります。設定は再起動後も残ります。WAKE と TALK は待機中もマイクを使います。呼びかけの判定は本体内で行い、待機中の LED は消灯します。

## 本体の中で動くもの

| 役割 | 実装 |
| --- | --- |
| 呼びかけ・発話区間 | 専用の呼びかけモデルと WebRTC VAD（libfvad）。発話直前の音も保持します。 |
| 日本語の聞き取り | [chibi-asr](stackchan/asr_s3/) の12層エンコーダー、3 bit 量子化、かな CTC。 |
| 返事の生成 | [日本語対話モデル v5](stackchan/training/SLM-LICENSE.md) に話題別の重みと短期記憶を追加。約684万は生成用の重みの合計で、共有部分は一度だけ数え、話題判定は除いています。 |
| 読み上げ | LexiBit-Yomi Fast から蒸留したかな用のモデルと [kome-30k](stackchan/chibi/student/kome.inc)（mio）。波形ができた部分から再生します。 |

短いやりとりを想定した実験用ファームです。似た音の名前や長い文は聞き違えることがあり、返事が文脈から外れることもあります。[対話モデルの評価と実際の誤答例](stackchan/training/corrections/RESULTS.md)

## ソースからビルド

ESP-IDF **5.5.4** の環境で実行します。配布 ZIP から音声認識モデルを復元し、対話用の重みをアプリに組み込みます。ビルドに必要なモデルの SHA-256 は [prepare_models.py](stackchan/prepare_models.py) に固定しています。

```sh
git clone --branch v0.10.0 --recurse-submodules https://github.com/ochisamu/stackchan-offline-talk.git
cd stackchan-offline-talk
mkdir -p .cache
curl -fL https://github.com/ochisamu/stackchan-offline-talk/releases/download/v0.10.0/stackchan-k151-offline-talk-v0.10.0.zip -o .cache/k151.zip
python stackchan/prepare_models.py .cache/k151.zip
idf.py -C stackchan -B "$PWD/.cache/build" build
```

[書き込み手順](stackchan/FIRMWARE_RELEASE.md)のアプリとブートローダー、パーティションテーブルにビルド出力を使い、残りの13ファイルは同じ版の ZIP から用意してください。[フラッシュの配置と USB 操作](stackchan/README.md)も参照してください。

## ライセンスと音声クレジット

本プロジェクトの自作コードは [Apache-2.0](LICENSE) で公開しています。個人利用、商用利用、改変、他のプロジェクトへの組み込みも歓迎します。

多くの方が公開してくださった技術のおかげで実現できました。このプロジェクトが、また誰かのものづくりのきっかけになれば嬉しいです。

| やりたいこと | 手順 |
| --- | --- |
| 自分のスタックチャンで遊ぶ | [配布版](stackchan/FIRMWARE_RELEASE.md)を書き込めば使えます。起動画面にクレジットを追加する作業はありません。 |
| コードを自分の製品やアプリに入れて配る | [LICENSE](LICENSE) と [NOTICE](NOTICE) を添えると簡単です。元の権利表示を残し、変更したファイルには変更した旨を明記してください。第三者のコードには各ライセンスが適用されます。 |
| ファームをそのまま配る | 公開 ZIP をそのまま渡すと、モデルやライブラリの権利表示も一緒に渡せます。 |
| モデルやデータを改変して配る | 下表の対象ごとに出典、ライセンス、変更点を示してください。CC BY-SA 4.0 の素材を翻案して共有する場合、翻案部分にも原則として同じ条件が適用されます。 |

[v0.8.1 時点の自作コード](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1)は引き続き [当時の MIT ライセンス](https://github.com/ochisamu/stackchan-offline-talk/blob/v0.8.1/LICENSE) で使えます。MIT と明記した自作の学習例や返答例のテキストも [MIT](licenses/MIT-ikai.txt) のままです。

### モデルと第三者の著作物

| 対象 | ライセンスと出典 |
| --- | --- |
| 音声認識 | Apache-2.0。逆瀬川さん（simulacra-inc）の [chibi-asr](https://github.com/simulacra-inc/chibi-asr) と nnn112358 さんの [C++ 移植](https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X) を使用。[変更点](licenses/chibi-asr-NOTICE.md) |
| かな候補の採点表 | CC BY 4.0。[Google FLEURS 日本語版の出典と加工内容](licenses/FLEURS.md) |
| 対話モデル v5・BPE 語彙・先読み候補表 | CC BY-SA 4.0。山下紗苗ほかの RealPersonaChat などを使用。[作者・学習元・加工内容](stackchan/training/SLM-LICENSE.md) |
| かなの抑揚と区切り | CC BY-SA 4.0。sizumita さんの [LexiBit-Yomi Fast](https://huggingface.co/sizumita/lexibit-yomi) から蒸留した重みとラベル。[変更点](licenses/LexiBit-Yomi.md)・[原著者の NOTICE](licenses/LexiBit-Yomi-NOTICE.txt)・[更新版の NOTICE](licenses/LexiBit-Yomi-20261222-NOTICE.txt) |
| 音声合成 | [kome-tts](https://github.com/satoru-net/kome-tts)（[NOTICE](licenses/kome-NOTICE.txt)）、shunmoridev さんの [mame-tts](https://github.com/shunmoridev/mame-tts)、逆瀬川さんの [chibi-tts](https://github.com/simulacra-inc/chibi-tts) と あいろぐさんの [chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98) を使用。移植コードは [Apache-2.0](stackchan/chibi/student/LICENSE)。[原著者の NOTICE](stackchan/chibi/student/NOTICE)・[mio の蒸留と変更点](stackchan/chibi/student/)・[chibi-runtime などの出典](licenses/chibi-NOTICE.md) |

その他の出典は [NOTICE](NOTICE) と [licenses/](licenses/) にまとめています。旧版の音声認識は [Ralomi の出典](licenses/Ralomi-NOTICE.md) を参照してください。

### 動画のコハク音声と旧版の音声

**学習データ：あみたろの声素材工房（https://amitaro.net/）**

動画のコハク音声は本プロジェクトで追加学習したものです。あみたろ氏本人の制作物ではありません。[コハクの音声モデル](stackchan/chibi/README.md#音声の帰属)は配布していません。v0.8.1 の配布版は標準話者 mio を使います。

[旧版 v0.1.0](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.1.0) の sanoTTS-jp 標準音声には、フリー素材キャラクター「つくよみちゃん」（© Rei Yumesaki）の音声データが使用されています（つくよみちゃんコーパス、CV：夢前黎）。この声を含む会話の録画・録音の公開、および出力音声から作った音声合成ソフトやその出力音声の公開はできません。[音声の利用条件](licenses/VOICE_TERMS.md)・[つくよみちゃんコーパス](https://tyc.rei-yumesaki.net/material/corpus/)
