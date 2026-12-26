# StackChan K151 オフライン会話ファーム v0.9.0

M5Stack StackChan K151（ESP32-S3、16 MiBフラッシュ）専用です。[配布ZIP](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.9.0) は chibi-tts の標準話者 **mio** を使用します。実演動画のコハク音声は含みません。認識、対話、読み上げに必要なモデルをすべて同梱しています。

## v0.9.0 の変更点

読み上げに [shunmoridev さんの mame-tts](https://github.com/shunmoridev/mame-tts) のエンコーダーを取り入れました。あいろぐさんの実装を基にした蒸留版デコーダーに合わせ、mio で再学習しています。実機用の音響モデルの重みは 2,248,384 B から 844,944 B に減りました。音声認識、対話、読みのモデルとデコーダーは v0.8.1 と同じです。[構成と再学習の手順](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.9.0/stackchan/chibi/mame)

## v0.8.1 の変更点

マイクを使ったあとに「読み上げを中止しました」と表示され、短い返事も再生できなくなる不具合を修正しました。音声合成の作業領域を分けて確保し、計算が終わった領域を再利用します。v0.8.0 の音声認識、対話、読み上げの各モデルと、約6.14秒の合成上限はそのままです。

## v0.8.0 の変更点

[対話モデル](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.9.0/stackchan/training/conversation11)を追加学習し、入力に応じて同じ層を最大4回追加で通すようにしました。旧アプリでは新しい model.bin は使えません。音声合成は約6.14秒まで扱えるようになり、雨の日の傘をすすめる返事が長さの上限で止まる問題を修正しました。

## 聞き取りと操作

話し始めると、録音しながら音声認識を進めます。短いあいさつも長い文も chibi-asr の12層で処理します。周囲が騒がしいときは、声と背景音の音量差も使って発話の終わりを判断します。長い文では返事に時間がかかることがあります。タップ1回で会話は1往復です。続けるときはもう一度頭か顔をタップします。

返事のあと、顔を左右にスワイプすると直前に聞き取った言葉と返事を切り替えられます。会話の返事は追加学習した対話モデルが本体で生成します。聞き間違いや、質問と合わない返事もあります。

## mio の蒸留について

**あいろぐさん（ailog）** の [chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98) から、[蒸留の手法と学習コード](https://github.com/Corvelis/chibi-tts-esp32/tree/14047c756ca01db448a321a3320fb3a3109d1e98/training)、ESP32-S3 向けの推論処理を使わせていただきました。 標準の mio から本プロジェクトで学習しました。あいろぐさんの話者モデルやキャラクター素材は収録していません。[移植と学習の詳細](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.9.0/stackchan/chibi/student)

## バックアップ

書き込むと現在のアプリやデータが上書きされます。十分に充電し、USBデータケーブルで接続して、シリアルモニターを閉じます。ZIPを展開したフォルダで作業し、以下の PORT を接続先（例 COM3 または /dev/ttyACM0）に置き換えてください。Windowsでは python の代わりに py も使えます。

```sh
python -m pip install "esptool>=5,<6"
python -m esptool --chip esp32s3 --port PORT flash-id
python -m esptool --chip esp32s3 --port PORT read-flash 0x0 0x1000000 stackchan-private-backup.bin
```

フラッシュ容量が16 MBで、読み出しが成功し、バックアップが16,777,216バイトあることを確認します。バックアップには設定や個人情報が入る場合があります。公開せず手元に保管してください。以前のバックアップは別名で残してください。

## 書き込み

### 公開版 v0.8.0 / v0.8.1（mio）からの更新

バックアップ後に、**新しい ZIP のアプリと 210000.bin を必ず一緒に**書き込んでください。アプリだけでは重みの照合に失敗します。ここで更新できたら一括書き込みは不要です。

```sh
python -m esptool --chip esp32s3 --port PORT write-flash 0x10000 stackchan_offline_voice.bin 0x210000 210000.bin
```

この2ファイルだけを更新した場合は、[v0.8.1 の ZIP](https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.8.1) を別フォルダに展開し、その中で同じコマンドを実行すれば v0.8.1 に戻せます。

### 初回、v0.7.0 以前、現在の版が分からない場合

次の11ファイルを一緒に書き込みます。全消去は不要です。音声認識用の4ファイルは、ファイル名の先頭がそれぞれの書き込み先です。旧版に戻すときも旧版のZIP一式を使います。モデルの一部に既存パーティション末尾の空き領域を使うため、他のバージョンのファイルと混ぜないでください。

```sh
python -m esptool --chip esp32s3 --port PORT write-flash --flash-mode dio --flash-freq 80m --flash-size 16MB 0x0 bootloader.bin 0x8000 partition-table.bin 0x10000 stackchan_offline_voice.bin 0x210000 210000.bin 0x3E0000 3e0000.bin 0x410000 410000.bin 0x9B0000 9b0000.bin 0xA50000 a50000.bin 0xB10000 model.bin 0xE10000 e10000.bin 0xEA0000 ea0000.bin
```

### 動作確認

書き込みと検証が完了したら頭をタップし、LEDが点いたら「こんにちは」と話しかけてください。電池表示をタップすると合成テストができます。会話にはPCもWi-Fiも不要です。音量と話速は顔を長押しして調整します。

モデルのエラーが出たら全11ファイルの組み合わせと書き込み先を確認してください。

## 元に戻す

同じ個体で取得した16 MiBのバックアップを使います。現在の内容は上書きされます。

```sh
python -m esptool --chip esp32s3 --port PORT write-flash 0x0 stackchan-private-backup.bin
```

## 出典とライセンス

- あいろぐさんの実装と移植部分は Apache-2.0 です。ZIP 内の `licenses/chibi-tts-esp32-LICENSE.txt`、`licenses/chibi-tts-esp32-NOTICE.txt`、`licenses/chibi-NOTICE.md` を参照してください。
- v0.9.0 の自作コードは Apache-2.0 です。ZIP の LICENSE と NOTICE を参照してください。
- エンコーダーは [mame-tts](https://github.com/shunmoridev/mame-tts/tree/df103c0fbfa4c4c5faf68404fb35f94f49831b5c) の音響モデルを基に変更・再学習しています。ZIP 内の licenses/mame-tts/NOTICE と licenses/chibi-NOTICE.md に出典と変更内容を収録しています。
- [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts/tree/f1d97065f3bd87586e2af41aef24e9acc8569c95)、[chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi/tree/d76d99c3c193db5bdd3086cb1723e80fb70749fd)、[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime/tree/2f92f5b1e471a8f871525d7263858e7fcabace5b) は Simulacra の Apache-2.0 のモデルとコードです。C++に移植し、音声合成では量子化したエンコーダーと蒸留したデコーダー・音高補正器を使います。chibi-yomi の旧モデル領域は使いません。
- sizumita さんの [LexiBit-Yomi Fast](https://huggingface.co/sizumita/lexibit-yomi) を教師にしたかな用の重みと音高・区切りラベルは [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) です。ZIP 内の `licenses/LexiBit-Yomi.md` と `licenses/LexiBit-Yomi-NOTICE.txt` を参照してください。
- 音声認識は逆瀬川さん（simulacra-inc）の [chibi-asr](https://github.com/simulacra-inc/chibi-asr) と、nnn112358 さんの [C++ 移植](https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X) をもとにしています。[学習元と変更点](https://github.com/ochisamu/stackchan-offline-talk/blob/v0.8.1/licenses/chibi-asr-NOTICE.md) と Apache-2.0 の全文は ZIP 内の licenses/ に同梱しています。
- 対話モデル v5 追加学習版（model.bin、内蔵のBPE語彙と先読み用の候補表を含む）は CC BY-SA 4.0 です。[RealPersonaChat ほか学習元の作者と加工内容](training/SLM-LICENSE.md)
- v0.9.0 をそのまま再配布する場合は、公開 ZIP を使うと必要な表示をまとめて渡せます。
- main から新しくビルドして配布する場合は、ルートの `LICENSE` と `NOTICE`、使用したコードやモデルのライセンスと出典を同梱してください。変更したファイルには変更した旨を明記します。[利用と再配布](https://github.com/ochisamu/stackchan-offline-talk/blob/main/README.md#ライセンスと音声クレジット)
