# StackChan K151 オフライン会話ファーム v0.10.0

M5Stack StackChan K151（ESP32-S3、16 MiB フラッシュ）専用です。[配布 ZIP](https://github.com/ochisamu/stackchan-offline-talk/releases/download/v0.10.0/stackchan-k151-offline-talk-v0.10.0.zip) は **mio** 版です。開発時のコハクの音声モデルや検証用の録音は含みません。

- 「スタックちゃん」と声をかけて会話を始められます。周囲の音が続くときの話し終わりの判定も見直しました。
- 読み上げには [kome-tts](https://github.com/satoru-net/kome-tts) の kome-30k を採用し、chibi-tts の標準話者 **mio** を教師に再学習しました。音響モデルは 844,944 バイトから 97,952 バイトになりました。
- 返事の生成に使う重みを話題に合わせて切り替えます。総パラメータ数は v0.9.0 の約297万から約684万へ。96の話題について453例を追加学習し、直前のやり取りを最長60秒引き継ぎます。

公開用の mio 版は ESP-IDF 5.5.4 でビルドし、PC 上で返答生成と音声合成を確認しました。配布 ZIP を書き込んだ K151 での動作確認はまだです。

## バックアップ

書き込むと現在のアプリやデータが上書きされます。十分に充電し、USBデータケーブルで接続して、シリアルモニターを閉じます。ZIPを展開したフォルダで作業し、以下の PORT を接続先（例 COM3 または /dev/ttyACM0）に置き換えてください。Windowsでは python の代わりに py も使えます。

```sh
python -m pip install "esptool>=5,<6"
python -m esptool --chip esp32s3 --port PORT flash-id
python -m esptool --chip esp32s3 --port PORT read-flash 0x0 0x1000000 stackchan-private-backup.bin
```

フラッシュ容量が16 MBで、読み出しが成功し、バックアップが16,777,216バイトあることを確認します。バックアップには設定や個人情報が入る場合があります。公開せず手元に保管してください。以前のバックアップは別名で残してください。

## 書き込み

初回も旧版からの更新も、**ZIP 直下の16ファイルをまとめて書き込みます**。全消去は不要です。旧版用の差分書き込みや `idf.py flash` だけではモデルが揃いません。`build-inputs/c105.bin` はアプリに組み込まれているため、個別に書き込まないでください。

```sh
python -m esptool --chip esp32s3 --port PORT write-flash --flash-mode dio --flash-freq 80m --flash-size 16MB 0x0 bootloader.bin 0x8000 partition-table.bin 0x10000 stackchan_offline_voice.bin 0x210000 210000.bin 0x230000 230000.bin 0x290000 290000.bin 0x399000 399000.bin 0x3E0000 3e0000.bin 0x410000 410000.bin 0x9B0000 9b0000.bin 0xA10000 a10000.bin 0xA50000 a50000.bin 0xB10000 model.bin 0xE10000 e10000.bin 0xE3B000 e3b000.bin 0xEA0000 ea0000.bin
```

## 話しかける

起動時に首が動くので、まわりに余裕を持たせます。「スタックちゃん」と呼んで、左右の LED が点いたら「こんにちは」と話しかけてください。返事のあと、顔を左右にスワイプすると、聞き取った言葉と返事を切り替えられます。

| モード | 聞き取りを始めるタイミング |
| --- | --- |
| **WAKE**（初期設定） | 「スタックちゃん」と呼ぶと、1回分の発話を待ちます。頭や画面のタップでも始められます。 |
| **TALK** | 呼びかけかタップで始め、返事のあとに続きの発話を待ちます。 |
| **TAP** | 頭や画面をタップしたときだけ聞き取ります。 |

顔を長押しして設定を開き、左下のモード名をタップすると切り替わります。設定は再起動後も残ります。WAKE と TALK は待機中もマイクを使います。呼びかけの判定は本体内で行い、待機中の LED は消灯します。

呼びかけに反応しない場合は設定が WAKE か TALK か確認し、頭のタップでも試してください。モデルのエラーが出た場合は、16ファイルの版と書き込み先を確認します。

## 元に戻す

同じ個体で取得した16 MiBのバックアップを使います。現在の内容は上書きされます。

```sh
python -m esptool --chip esp32s3 --port PORT write-flash 0x0 stackchan-private-backup.bin
```

## 出典とライセンス

- [kome-tts](https://github.com/satoru-net/kome-tts) の構成を移植し、mio で再蒸留しました。原文は ZIP 内の licenses/kome-NOTICE.txt にあります。kyoro さんの [kome-tts-esp32](https://github.com/kyoro/kome-tts-esp32) と [awa-tts-esp32](https://github.com/kyoro/awa-tts-esp32) を演算とメモリ配置の参考にしました。
- あいろぐさんの実装と移植部分は Apache-2.0 です。ZIP 内の `licenses/chibi-tts-esp32-LICENSE.txt`、`licenses/chibi-tts-esp32-NOTICE.txt`、`licenses/chibi-NOTICE.md` を参照してください。
- v0.10.0 の自作コードは Apache-2.0 です。ZIP の LICENSE と NOTICE を参照してください。
- 旧版のエンコーダーは [mame-tts](https://github.com/shunmoridev/mame-tts/tree/df103c0fbfa4c4c5faf68404fb35f94f49831b5c) の音響モデルを基に変更・再学習しています。ZIP 内の licenses/mame-tts/NOTICE と licenses/chibi-NOTICE.md に出典と変更内容を収録しています。
- [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts/tree/f1d97065f3bd87586e2af41aef24e9acc8569c95)、[chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi/tree/d76d99c3c193db5bdd3086cb1723e80fb70749fd)、[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime/tree/2f92f5b1e471a8f871525d7263858e7fcabace5b) は Simulacra の Apache-2.0 のモデルとコードです。C++に移植し、音声合成では量子化したエンコーダーと蒸留したデコーダー・音高補正器を使います。chibi-yomi の旧モデル領域は使いません。
- sizumita さんの [LexiBit-Yomi Fast](https://huggingface.co/sizumita/lexibit-yomi) を教師にしたかな用の重みと音高・区切りラベルは [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) です。ZIP 内の `licenses/LexiBit-Yomi.md` と `licenses/LexiBit-Yomi-NOTICE.txt` を参照してください。
- 音声認識は逆瀬川さん（simulacra-inc）の [chibi-asr](https://github.com/simulacra-inc/chibi-asr) と、nnn112358 さんの [C++ 移植](https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X) をもとにしています。[学習元と変更点](https://github.com/ochisamu/stackchan-offline-talk/blob/v0.10.0/licenses/chibi-asr-NOTICE.md) と Apache-2.0 の全文は ZIP 内の licenses/ に同梱しています。
- 対話モデル v5 追加学習版（model.bin、話題別の重み、内蔵の BPE 語彙と先読み用の候補表を含む）は CC BY-SA 4.0 です。[RealPersonaChat ほか学習元の作者と加工内容](training/SLM-LICENSE.md)
- v0.10.0 をそのまま再配布する場合は、公開 ZIP を使うと必要な表示をまとめて渡せます。
- main から新しくビルドして配布する場合は、ルートの `LICENSE` と `NOTICE`、使用したコードやモデルのライセンスと出典を同梱してください。変更したファイルには変更した旨を明記します。[利用と再配布](https://github.com/ochisamu/stackchan-offline-talk/blob/main/README.md#ライセンスと音声クレジット)
