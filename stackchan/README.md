> このブランチでは [chibiの実験手順と容量制限](chibi/README.md) も確認してください。追加の重みを5か所に書き込みます。

# StackChan のオフライン日本語会話

M5Stack StackChan K151 の内蔵マイクで話し終わりを検出し、Ralomiでかなに変換し、端末内の知識または日本語の小型言語モデルで返答を作ります。sanoTTS-jp が本体スピーカーで読み上げます。推論はすべて ESP32-S3 上で動き、USBを外しても電池で使えます。

| 待ち受け | 会話の直後 |
| --- | --- |
| ![実機の待ち受けアニメーション](images/idle.gif) | ![実機が認識と生成を終えて表示した返事](images/reply.png) |

## 音声クレジット

**学習データ：あみたろの声素材工房（https://amitaro.net/）**

StackChan用のコハク音声モデルは、本プロジェクトが sanoTTS-jp を追加学習して制作しました。あみたろ氏本人が制作したモデルではありません。CharaDockで使われる参照音声と、それをもとに Irodori-TTS で生成した音声を学習に使いました。[あみたろの声素材工房](https://amitaro.net/)・[声素材の利用規約](https://amitaro.net/voice/voice_rule/)・[コハク版の学習方法](voice/kohaku/README.md)

ベースモデルにはフリー素材キャラクター「つくよみちゃん」（© Rei Yumesaki）の音声データ（つくよみちゃんコーパス、CV：夢前黎）が使用されています。コハク版は追加学習後のデコーダーと元のデコーダーを混合しています。派生モデルと生成音声には元モデルの利用条件が引き継がれます。[つくよみちゃんコーパス](https://tyc.rei-yumesaki.net/material/corpus/)・[sanoTTS-jpの帰属表示](voice/kohaku/NOTICE-sanoTTS.txt)・[モデル利用条件](voice/kohaku/LICENSE-MODEL.md)・[生成音声の利用条件](../licenses/VOICE_TERMS.md)

### 再配布する方へ

- 同梱する対話モデル v5（`model.bin`、BPE語彙を含む）は CC BY-SA 4.0 で提供します。学習元の RealPersonaChat の作者と、かなへの変換・追加学習・量子化の内容は[対話モデルのライセンスと学習元](training/SLM-LICENSE.md)に記載しています。

- このプロジェクトで作成したソースコードには [MIT License](../LICENSE) が適用されます。音声モデル、試聴音声、同梱する第三者のコードには、それぞれの条件が適用されます。
- コハク音声モデルについて、あみたろの声素材工房では学習・実験目的の共有を認めています。ソフトへの同梱など一般向けの配布・公開は事前相談の対象です。モデルを渡す際は規約も受け手に案内してください。[音声モデルの配布条件](https://amitaro.net/voice/voice_rule/)
- つくよみちゃんの会話AI向け規約では、別キャラクターとの会話動画等の公開を利用者に許可する場合、標準のクレジットに加えて会話画面への常時表示が必要です。公開を許可しない場合は、その旨を含む案内を利用者が確認できる場所に掲示してください。[会話AI向けの公式規約と表記例](https://tyc.rei-yumesaki.net/material/corpus/)

## 使い方

- 頭に軽く触れて離すか、画面をタップすると会話が始まります。「どうぞ話してね」が出たら話してください。声を検出すると「聞いてるよ」に切り替わり、下のメーターが音量を示します。
- 聞き取り中は、本体の左右にある12個のLEDが淡いミント色に点灯します。点灯したらすぐに話せます。マイクを閉じるとすぐに消えます。
- 画面右上に電池残量を表示します。充電中は稲妻、残量15%以下は充電していなければ橙色、残量を取得できないときは `--` で示します。画面スリープ中は消灯します。
- 本体左側のUSB-C端子の横にある電源ボタンを短く押して離すと、電源が切れます。画面が消えているときも同じ操作です。音声認識や返事の生成・合成中に押すと、その処理の区切りで終了します。バッテリーで再び起動するには、同じボタンを短く押します。
- 待ち受けや聞き直しの画面で60秒操作がないと、液晶とバックライトが消えます。頭か顔をタップすると画面が戻り、そのまま聞き取りが始まります。
- 声が途切れて0.3秒で認識を始め、通常は0.64秒で話し終わりと判断します。同じ発話の途中で長めの間を取ったときは、認識中に限って最長0.88秒まで続きを聞きます。話し始めるまで約4秒待ち、無音なら待ち受けに戻ります。発話は開始検出から最長10秒です。
- 考えているときは首を少し横に向け、合成中に正面へ戻します。返事を話し始めると一度うなずきます。録音中と待ち受け中はサーボの保持トルクを解除します。
- 考えている間は視線が上に動き、話すときは合成した音声の強弱で口が動きます。返答の字幕は2行ずつ切り替わり、数秒後に顔だけの待ち受けに戻ります。
- 読み上げ中は頭を軽くタップすると中断できます。返事のあと、ミント色のLEDが点いている約2.8秒はタップせず次の発話ができます。頭をタップすると続け聞きを終了します。自動で聞き直すのは続けて3回までです。
- 待ち受けで顔を長押しすると、音量3段階と速さ2段階を選べます。「完了」で戻ります。設定は再起動後も引き継ぎます。
- 対話モデルは発話ごとに返答を作ります。長い質問や名前の訂正、込み入った否定文で文脈を外すことがあります。

## 音声と対話モデル

音声認識では、Ralomiの出力から最大6通りの読み候補を本体内で追跡します。同じ読みになる経路の確率を合わせ、発話の最後に読みを選びます。候補は発話ごとにリセットします。

音声認識は Ralomi W16A16、対話は RLCD 版から追加学習した StackChan 用 BPE W8A8 v5（3,074,496 バイト）、音声合成はCharaDockのコハクの声で追加学習した [sanoTTS-jp v4](voice/kohaku/README.md) を使用します。StackChanの名前、暑さ・寒さや疲れの否定、遊びの誘いについては、よくある言い回しに一致すれば端末内の短い返事を使います。これらは語句の一致による応答です。ほかの入力は知識表と生成モデルが処理します。初期音量は200/255、初期速度は「ゆっくり」です。音素を長めに発音し、母音などで周期が安定した部分と低音量の区間にノイズ抑制をかけます。[v5の名前訂正・評価・再現手順](training/corrections/RESULTS.md)・[v4の学習・評価・再現手順](training/RESULTS.md)・[RLCDでの候補比較](https://github.com/ochisamu/sanoTTS-jp-RLCD4.2/blob/9e147ebcee24e8e513a8edeb9e935591d24453ca/experiments/offline-voice/docs/JMICRO_TRIAL.md)・[v3の評価](https://github.com/ochisamu/sanoTTS-jp-RLCD4.2/blob/9e147ebcee24e8e513a8edeb9e935591d24453ca/experiments/offline-voice/docs/SLM_V3.md)

発話区間の検出には端末内のWebRTC VADを使います。タップ後、マイク起動時のノイズを160ミリ秒除き、続く80ミリ秒の音声を保存してからLEDを点けます。この80ミリ秒で周囲の音量も測ります。画面に案内を描く間も録音を続け、16 kHzの音声を20ミリ秒ずつ判定します。語頭を残して切り出し、すぐに話し始めたときは認識器の前置きに必要な無音をメモリ上で補います。[libfvad](https://github.com/dpirch/libfvad)・[ライセンス](components/fvad/LICENSE)

## ビルドと書き込み

ビルド済みZIPを使う場合は、[配布ファームの書き込み手順](FIRMWARE_RELEASE.md)を参照してください。すでに同じ配置のStackChan版を導入済みなら、アプリ単体で更新できます。

ESP-IDF 5.5.4を有効にし、リポジトリのルートで以下を実行します。初回の構成時にlibfvad v1.0と、サーボ制御に使う[M5Stack公式StackChan-BSP](https://github.com/m5stack/StackChan-BSP/tree/e2f3b02dbe7f28e26a02adc72bef3aa2c545e4a0)を取得し、SHA-256を照合します。生成済みの知識・字幕テーブルは `stackchan/generated/reply_assets.h` に収録しています。Ralomi の取得スクリプトは認識器の特徴抽出コードも用意します。[Ralomiの出典と条件](../licenses/Ralomi-NOTICE.md)

```sh
python3 tools/fetch_ralomi.py
python3 stackchan/chibi/prepare.py
idf.py -C stackchan -B "$PWD/.cache/build" build
```

K151用に16 MiBのフラッシュとQuad PSRAMを設定しています。USBポートを実機に照合し、元の構成に戻せるよう16 MiB全体を保存してから書き込みます。アドレスは[StackChan用パーティション表](partitions.csv)に対応します。

| 書き込み先 | 内容 |
| --- | --- |
| `0x000000` | `.cache/build/bootloader/bootloader.bin` |
| `0x008000` | `.cache/build/partition_table/partition-table.bin` |
| `0x010000` | `.cache/build/stackchan_offline_voice.bin`（このブランチでは最大2 MiB） |
| `0x410000` | `.cache/ralomi/esp32s3/ralomi_w16a16_stream100.espdl` |
| `0x910000` | [コハク音声モデルと再現手順](voice/kohaku/README.md)。従来の声は [tts-v4.bin](https://github.com/ochisamu/sanoTTS-jp-RLCD4.2/blob/9e147ebcee24e8e513a8edeb9e935591d24453ca/experiments/offline-voice/docs/REPRODUCE.md) |
| `0xA10000` | 任意の検証音声。リトルエンディアンのサンプル数 uint32 ＋ 16 kHz mono float32（1～5秒） |
| `0xB10000` | `.cache/stackchan-slm-v5/avg-varied-subword/model.bin`（[対話モデルの準備](training/corrections/RESULTS.md)） |

WindowsではCOMポートに対応するWindows版esptoolを使います。全フラッシュを戻す場合は、保存した同じ個体の16 MiBイメージを `0x0` に書き込みます。バックアップとモデルはローカルに保存します。

## USBでの確認

115200 baud、UTF-8、LF区切り。日常の操作にUSBホストは不要です。

| コマンド | 動作 |
| --- | --- |
| `ID` | ファーム構成、対話モデルのSHA-256、頭のSi12T検出結果、バックライト電源の状態 |
| `CHAT` | 実マイクから発話終了を検出して会話を1回 |
| `ASKSAY きょーわつかれました` | かなの質問に対する返答と読み上げ |
| `TESTCHAT` | 保存した検証音声に発話検出・音声認識を適用し、返答を読み上げ |
| `REC` | 指示した時だけ5秒録音し、ヘッダーに続いて320,000バイトのステレオPCM16を送信 |
| `FRAME` | 現在の液晶フレームを `RGB:320:240` ＋ RGB888 で転送 |

### 返事が出るまでの計測

返事の冒頭を合成したらスピーカーに渡し、再生中に続きを合成します。同じ挨拶で比較する場合は、USBログの `ASR_MS`（認識）、`REPLY_MS`（首の準備を含む返答処理）、`TTS_FIRST_QUEUE_MS`（読み上げ開始処理から最初の音声をスピーカーに渡すまで）、`TTS_ALL_PCM_MS`（同じ起点から全文の音声がそろうまで）を記録します。実際の第一声までの時間は録音で測ります。
