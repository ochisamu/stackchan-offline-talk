# StackChan K151 オフライン会話ファーム

対象は M5Stack StackChan K151（ESP32-S3、16 MiB flash）です。このZIPには、起動用ファイル、会話アプリ、音声認識モデル Ralomi W16A16、対話モデル v5、第三者のライセンスが入っています。会話には、別途、対応する音声合成モデルが1つ必要です。接続したPCは初回の書き込みに使用し、実行時の推論は本体で行います。

スタックチャンの標準音声には、フリー素材キャラクター「つくよみちゃん」（© Rei Yumesaki）の音声データが使用されています（つくよみちゃんコーパス、CV：夢前黎）。この声を含む会話の録画・録音の公開、および出力音声から作った音声合成ソフトやその出力音声の公開はできません。[音声の利用条件](licenses/VOICE_TERMS.md)・[つくよみちゃんコーパス](https://tyc.rei-yumesaki.net/material/corpus/)

## すでに同じStackChan版を使っている場合

下表と同じ配置で対応する音声と対話モデルv5を導入済みなら、アプリだけを書き換えます。更新時は全消去しないでください。ZIPを展開し、シリアルモニターを閉じ、次の例の PORT を実機のポート名に置き換えてください。書き込み前にその個体のバックアップを手元に保存してください。コマンド例は esptool v4.12 用です。

```sh
python -m esptool --chip esp32s3 --port PORT read_flash 0x0 0x1000000 stackchan-private-backup.bin
python -m esptool --chip esp32s3 --port PORT write_flash 0x10000 stackchan_offline_voice.bin
```

## 新品または別のファームから導入する場合

先に下表の6ファイルをすべて用意してください。必要な音声合成モデルがないと、起動時に「本体・モデルを確認してね」と表示されます。RLCD版やメーカー出荷時のパーティション配置は異なります。

| アドレス | ファイル | 入手方法 |
| --- | --- | --- |
| 0x000000 | bootloader.bin | 同梱 |
| 0x008000 | partition-table.bin | 同梱 |
| 0x010000 | stackchan_offline_voice.bin | 同梱 |
| 0x410000 | ralomi_w16a16_stream100.espdl | 同梱。上流モデルをそのまま使用 |
| 0x910000 | saanotts-jp-v4-int8.bin | 別途取得。[sanoTTS-jp 標準音声](https://github.com/ayutaz/sanoTTS-jp/releases/tag/v1.0.0) |
| 0xB10000 | model.bin | 同梱（CC BY-SA 4.0）。StackChan v5 BPE W8A8、3,074,496バイト。[v5の再現手順](training/corrections/RESULTS.md) |

標準音声は、[公式リリース](https://github.com/ayutaz/sanoTTS-jp/releases/tag/v1.0.0)から `saanotts-jp-v4-int8.bin` を取得してください。公式版の SHA-256 は `a1eb6b0812e2ad2a228836088a3e34160cb66731492fb957a5891605db2fa1b6` です。[公式モデルの利用条件](https://github.com/ayutaz/sanoTTS-jp/blob/v1.0.0/LICENSE-MODEL.md)

手元で作成したコハク版を使用する場合は、コマンドの `saanotts-jp-v4-int8.bin` を `kohaku-int8.bin` に置き換えてください。[コハク版の手順](voice/kohaku/README.md)

6ファイルを同じディレクトリに置き、上記のバックアップを取得してから次を実行します。0xA10000 の検証音声は通常の会話には不要です。

```sh
python -m esptool --chip esp32s3 --port PORT write_flash --flash_mode dio --flash_freq 80m --flash_size 16MB 0x0 bootloader.bin 0x8000 partition-table.bin 0x10000 stackchan_offline_voice.bin 0x410000 ralomi_w16a16_stream100.espdl 0x910000 saanotts-jp-v4-int8.bin 0xB10000 model.bin
```

起動したら頭に軽く触れて離し、LEDが点いたら話しかけます。ファイルを照合するには、展開先で `sha256sum -c SHA256SUMS` を実行してください。

## 帰属と再配布

対話モデル v5（`model.bin`、内蔵のBPE語彙を含む）は CC BY-SA 4.0 です。RealPersonaChat ほか学習元の作者、使用版、加工内容を[対話モデルのライセンスと学習元](training/SLM-LICENSE.md)に記載しています。

オリジナルのアプリコードはMITです。Ralomiは © 2026 ayousanz、Apache License 2.0です。本アプリは上流の特徴抽出と語彙を使用し、ストリーミング推論の統合と、かな候補の探索処理を変更しています。[Ralomiのモデルと条件](https://huggingface.co/ayousanz/ralomi/tree/2f9f750bea1009a6766b93a1e03318213245a2f6)

ESP-IDF 5.5.4、FreeRTOS、Xtensa HAL、TLSF、Mbed TLS（Apache-2.0を選択）、newlib、GCCランタイム、ESP-DL（FlatBuffersを含む）、ESP-DSP、M5Unified、M5GFX、efont、StackChan-BSP、FTServo、WebRTC/libfvad、sanoTTS-jp のライセンスと帰属表示は ZIP の `licenses/` に収録しています。再配布するときはこのディレクトリと `LICENSE` を同梱してください。依存バージョンは `dependencies.lock` に記録しています。

**学習データ：あみたろの声素材工房（https://amitaro.net/）**

別途導入するコハク版は、本プロジェクトが「あみたろの声素材工房」の声を学習に使用して制作したモデルです。あみたろ氏本人の制作物ではありません。sanoTTS-jpのベースモデルにはフリー素材キャラクター「つくよみちゃん」（© Rei Yumesaki、CV：夢前黎）の音声データが使用されています。音声つきモデルや生成音声を公開する際は、それぞれの条件が適用されます。[あみたろの声素材工房](https://amitaro.net/voice/voice_rule/)・[つくよみちゃんコーパス](https://tyc.rei-yumesaki.net/material/corpus/)・[sanoTTS-jpモデル利用条件](https://github.com/ayutaz/sanoTTS-jp/blob/v1.0.0/LICENSE-MODEL.md)
