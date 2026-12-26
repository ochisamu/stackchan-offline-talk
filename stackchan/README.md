# StackChan のオフライン日本語会話

M5Stack StackChan K151 の内蔵マイクで話し終わりを検出し、chibi-asr でかなに変換し、日本語の小型言語モデルで返答を作ります。chibi-tts の標準話者 mio が本体スピーカーで読み上げます。推論はすべて ESP32-S3 上で動き、USBを外しても電池で使えます。

| 待ち受け | 会話の直後 |
| --- | --- |
| ![実機の待ち受けアニメーション](images/idle.gif) | ![実機が認識と生成を終えて表示した返事](images/reply.png) |

## 配布版と動画の声

[配布版の導入手順](FIRMWARE_RELEASE.md)・[chibi-tts の実装と測定結果](chibi/README.md)・[出典と変更点](../licenses/chibi-NOTICE.md)

v0.9.0 では [mame-tts のエンコーダーを再蒸留](chibi/mame/) し、従来のデコーダーと組み合わせました。デコーダーは、あいろぐさんの [chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32) の手法で [mio を蒸留](chibi/student/) しています。動画のコハク音声は追加学習した実験用モデルです。以下は動画のクレジットです。

**学習データ：あみたろの声素材工房（https://amitaro.net/）**

[旧版の sanoTTS-jp 音声について](voice/kohaku/README.md)

### 再配布する方へ

- 同梱する対話モデル v5（`model.bin`、BPE語彙を含む）は CC BY-SA 4.0 で提供します。学習元の RealPersonaChat の作者と、かなへの変換・追加学習・量子化の内容は[対話モデルのライセンスと学習元](training/SLM-LICENSE.md)に記載しています。

- 現在の自作コードは [Apache-2.0](../LICENSE) です。個人利用、商用利用、改変、他のプロジェクトへの組み込みも歓迎します。配布時の表示は [NOTICE](../NOTICE)、モデルと第三者の条件は [利用と再配布](../README.md#ライセンスと音声クレジット) を参照してください。
- コハク音声モデルについて、あみたろの声素材工房では学習・実験目的の共有を認めています。ソフトへの同梱など一般向けの配布・公開は事前相談の対象です。モデルを渡す際は規約も受け手に案内してください。[音声モデルの配布条件](https://amitaro.net/voice/voice_rule/)
- 旧版 v0.1.0 で使ったつくよみちゃんの会話AI向け規約では、別キャラクターとの会話動画等の公開を利用者に許可する場合、標準のクレジットに加えて会話画面への常時表示が必要です。公開を許可しない場合は、その旨を含む案内を利用者が確認できる場所に掲示してください。[会話AI向けの公式規約と表記例](https://tyc.rei-yumesaki.net/material/corpus/)

## 使い方

待ち受けは顔と電池だけです。聞き取った言葉が口の下にミント色で自動表示され、続いて同じ場所に返事の字幕が出ます。長い入力は2行ずつ約2.4秒ごとに切り替わります。返事が終わったあとも、顔を左右どちらかにスワイプすると聞き取った言葉と返事を切り替えられます。履歴は直前の1回分だけをRAMに保持し、次の録音、設定、スリープで消去します。

- 頭に軽く触れて離すか、画面をタップすると聞き取りが始まります。口の下のメーターで音量が分かります。録音上限の残り3秒から数字が出ます。
- 聞き取り中は、本体の左右にある12個のLEDが淡いミント色に点灯します。点灯したらすぐに話せます。マイクを閉じるとすぐに消えます。
- 右上の電池マークは充電中に稲妻が付きます。残量15%以下になると数字も表示し、充電中でなければ橙色に変わります。設定画面では常に残量を数字で確認できます。
- 本体左側のUSB-C端子の横にある電源ボタンを短く押して離すと、電源が切れます。画面が消えているときも同じ操作です。音声認識や返事の生成・合成中に押すと、その処理の区切りで終了します。バッテリーで再び起動するには、同じボタンを短く押します。
- 待ち受けや聞き直しの画面で60秒操作がないと、液晶とバックライトが消えます。頭か顔をタップすると画面が戻り、そのまま聞き取りが始まります。
- 声が途切れて0.48秒でいったん認識を進め、通常は1.08秒、再判定中は最長1.32秒まで続きを待ちます。話し始めてから0.9秒以内の短い発話では1.28秒待ちます。話し始めるまで約4秒待ち、無音なら待ち受けに戻ります。発話は開始検出から最長10秒です。
- 考えているときは首を少し横に向け、合成中に正面へ戻します。返事を話し始めると一度うなずきます。録音中と待ち受け中はサーボの保持トルクを解除します。
- 考えている間は視線が上に動き、話すときは合成した音声の強弱で口が動きます。返答の字幕は2行ずつ切り替わり、数秒後に顔だけの待ち受けに戻ります。
- 読み上げ中は頭を軽くタップすると中断できます。返事が終わっても、中断しても、マイクをオフにしたまま待ち受けに戻ります。次に話したいときは、もう一度頭か顔をタップしてください。
- 待ち受けで顔を長押しすると、音量3段階と速さ2段階を選べます。「完了」で戻ります。設定は再起動後も引き継ぎます。
- 対話モデルは発話ごとに返答を作ります。長い質問や名前の訂正、込み入った否定文で文脈を外すことがあります。

## 音声と対話モデル

話し始めると、録音しながら音声認識を進めます。短いあいさつも長い文も chibi-asr の12層で処理します。周囲が騒がしいときは、声と背景音の音量差も使って発話の終わりを判断します。長い文では返事に時間がかかることがあります。[認識モデルの出典](../licenses/chibi-asr-NOTICE.md)

音声認識は chibi-asr、対話は RLCD 版から追加学習した StackChan 用 BPE W8A8 v5（3,145,648 バイト）、音声合成は chibi-tts（mio） を使用します。会話の返事は本体の [v5 追加学習版](training/conversation11/) が生成します。配布 ZIP の model.bin にこの重みを収録しています。名前や計算、操作案内も同様で、以前の機種のボタンを案内するなどの誤答があります。読み上げには生成したかなをそのまま渡します。字幕は読みが一致した場合に漢字交じりで表示します。生成を速めるため、次のトークン候補をまとめて v5 で検証し、逐次生成と一致する部分だけを使います。初期音量は200/255、初期速度は「ゆっくり」です。[v5の名前訂正・評価・再現手順](training/corrections/RESULTS.md)・[v4の学習・評価・再現手順](training/RESULTS.md)・[RLCDでの候補比較](https://github.com/ochisamu/sanoTTS-jp-RLCD4.2/blob/9e147ebcee24e8e513a8edeb9e935591d24453ca/experiments/offline-voice/docs/JMICRO_TRIAL.md)・[v3の評価](https://github.com/ochisamu/sanoTTS-jp-RLCD4.2/blob/9e147ebcee24e8e513a8edeb9e935591d24453ca/experiments/offline-voice/docs/SLM_V3.md)

発話区間の検出には端末内のWebRTC VADを使います。タップ後、マイク起動時のノイズを160ミリ秒除き、続く80ミリ秒の音声を保存してからLEDを点けます。この80ミリ秒で周囲の音量も測ります。画面に案内を描く間も録音を続け、16 kHzの音声を20ミリ秒ずつ判定します。語頭を残して切り出し、すぐに話し始めたときは認識器の前置きに必要な無音をメモリ上で補います。[libfvad](https://github.com/dpirch/libfvad)・[ライセンス](components/fvad/LICENSE)

v0.8.1 と同じく、返事を生成する直前に、入力の区切りを第3ブロックに最大4回通し直します。USBコマンド `LMBENCH きょうはあめですね` で読み上げずに生成し、`LM_METRICS` の `loops` で追加回数を確認できます。読み上げの上限は[約6.14秒](chibi/lexibit/)です。

## ビルドと書き込み

ビルド済みZIPを使う場合は、[配布ファームの書き込み手順](FIRMWARE_RELEASE.md)を参照してください。公開版 v0.8.0 / v0.8.1 からはアプリと `210000.bin` を一緒に更新します。初回や他の版からの更新はモデルを含む一式を書き込んでください。

ESP-IDF 5.5.4を有効にし、リポジトリのルートで以下を実行します。初回の構成時にlibfvad v1.0と、サーボ制御に使う[M5Stack公式StackChan-BSP](https://github.com/m5stack/StackChan-BSP/tree/e2f3b02dbe7f28e26a02adc72bef3aa2c545e4a0)を取得し、SHA-256を照合します。字幕の表は `stackchan/generated/reply_assets.h` に収録しています。配布版のビルドには、配布ZIPの4つのASRファイルを結合します。**結合した host-only.bin はビルド専用です。直接書き込むと他のモデルを破損します。**

```sh
git submodule update --init
mkdir -p .cache
curl -fL https://github.com/ochisamu/stackchan-offline-talk/releases/download/v0.9.0/stackchan-k151-offline-talk-v0.9.0.zip -o .cache/k151.zip
unzip -o .cache/k151.zip 210000.bin 410000.bin ea0000.bin a50000.bin 3e0000.bin -d .cache
cat .cache/410000.bin .cache/ea0000.bin .cache/a50000.bin .cache/3e0000.bin > .cache/host-only.bin
echo "6df2da097e46be9325113567fcc9006960184fe6e1936afb2997c5f4e40ab7a7  .cache/host-only.bin" | sha256sum -c - &&
idf.py -C stackchan -B "$PWD/.cache/build" -DK151_LEXIBIT=ON -DK151_STREAM_MODEL:FILEPATH="$PWD/.cache/host-only.bin" -DK151_MAME_ENCODER:FILEPATH="$PWD/.cache/210000.bin" build
```

K151用に16 MiBのフラッシュとQuad PSRAMを設定しています。USBポートを実機に照合し、元の構成に戻せるよう16 MiB全体を保存してから書き込みます。アドレスは[StackChan用パーティション表](partitions.csv)に対応します。

| 書き込み先 | 内容 |
| --- | --- |
| `0x000000` | `.cache/build/bootloader/bootloader.bin` |
| `0x008000` | `.cache/build/partition_table/partition-table.bin` |
| `0x010000` | `.cache/build/stackchan_offline_voice.bin`（このブランチでは最大2 MiB） |
| 0x3E0000、0x410000、0xA50000、0xEA0000 | ASRの 3e0000.bin、410000.bin、a50000.bin、ea0000.bin |
| 0x210000、0x9B0000、0xE10000 | v0.9.0 の配布ZIP内の 210000.bin、9b0000.bin、e10000.bin |
| 0xB10000 | [配布ZIP](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.9.0)の model.bin |

WindowsではCOMポートに対応するWindows版esptoolを使います。全フラッシュを戻す場合は、保存した同じ個体の16 MiBイメージを `0x0` に書き込みます。バックアップとモデルはローカルに保存します。

## USBでの確認

115200 baud、UTF-8、LF区切り。日常の操作にUSBホストは不要です。

| コマンド | 動作 |
| --- | --- |
| `ID` | ファーム構成、対話モデルのSHA-256、頭のSi12T検出結果、バックライト電源の状態 |
| `CHAT` | 実マイクから発話終了を検出して会話を1回 |
| `ASKSAY きょーわつかれました` | かなの質問に対する返答と読み上げ |
| `TESTCHAT` | 別途保存した検証音声（配布ZIPには未収録）に発話検出・音声認識を適用し、返答を読み上げ |
| `TESTFOLLOW` | 旧コマンドとの互換用。`TESTCHAT` と同じく1回で終了し、返事の後もマイクを開かない |
| `REC` | 指示した時だけ5秒録音し、ヘッダーに続いて320,000バイトのステレオPCM16を送信 |
| `FRAME` | 現在の液晶フレームを `RGB:320:240` ＋ RGB888 で転送 |

### 返事が出るまでの計測

蒸留版は全文を一度に合成します。`TURN_FIRST_QUEUE_MS` は発話終了判定から最初の音声を再生キューに入れるまでです。終了判定を待つ時間とスピーカーの遅延は含みません。`CHIBIBENCH こんにちは` で再生せずに合成した場合、RTF は `CHIBI_SYNTH_MS × 24 ÷ samples` です。サンプル数は `CHIBI_PSRAM` の行に表示されます。
