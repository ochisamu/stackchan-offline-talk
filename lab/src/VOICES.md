# 17種類の音声合成を試す

[声を聴く](https://ochisamu.github.io/stackchan-offline-talk/lab/) · [入力と認識](https://ochisamu.github.io/stackchan-offline-talk/lab/#mic) · [モデルと権利表示](https://ochisamu.github.io/stackchan-offline-talk/lab/conditions.html)

最初の画面は試聴用です。行のモデル名やサイズを押すと、その場で音声を合成します。「順番に聴く」はリストの先頭から次のモデルに切り替えます。今のモデルで同じ文をもう一度再生するときだけ、直前の波形を再利用します。別の音声を生成するとき、再生を中止するときは前の Worker を破棄します。録音、合成音声、入力文、認識結果は保存も送信もしません。アドレスには選んだモデルと画面、並べ替えの項目と向きが入ります。

旧来の A/B テストは[実機向けの比較](https://ochisamu.github.io/stackchan-offline-talk/lab/compare.html)に移動しました。以前の構成リンクは引き続き利用できます。追加したブラウザ用のモデルを実機に移植したという意味ではありません。

## モデルの出典

個人制作の非公式デモです。各モデルの一覧・散布図・実機向け比較から、配布元とこのラボでの変更点を確認できます。[全24構成の出典](../conditions.html#references) と個別の表示は [references.mjs](../references.mjs) を共有しています。リリースの記録と原作者のモデルを別々に案内し、派生版では元モデルや移植に使った実装も示しています。

## 公開順・並べ替えとグラフ

初期表示は構成ごとの公開日時が新しい順です。[公開日と根拠](../conditions.html#ranking)は [releases.mjs](../releases.mjs) を参照してください。同じ項目を押すと逆順になり、プレーヤーの前後移動と連続再生にも反映されます。

[サイズと処理時間の散布図](https://ochisamu.github.io/stackchan-offline-talk/lab/?plot=ms)では、点や下のプルダウンからモデルを選べます。[音声認識のメモリ](https://ochisamu.github.io/stackchan-offline-talk/lab/?plot=memory#mic)も表示できます。声のデータと認識モデルは同じ単位で比較できるよう、1 MB を 1,000,000 B としています。音声合成のサイズだけ対数目盛です。

[一覧の参考値](../profiles.json) は、同じ短文とその実機版 kome-30k の出力に前後 240 ms の無音を追加した波形で測っています。合成・認識ともに1回の予備実行後に3回の中央値を取り、別々の Worker で3セット繰り返した中央値を掲載します。実機向け詳細比較の18本平均とは条件が異なります。

メモリは Chrome DevTools Protocol の Runtime.getHeapUsage が返す usedSize と backingStorageSize の合計の増分です。Worker の共通コード読み込み後と、同一入力の処理後に推論関数を保持した状態で、それぞれ HeapProfiler.collectGarbage を2回行ってから取得します。各セットの内訳は js と buffers に記録しています。Wasm が確保したメモリの未使用部分も含みます。ブラウザの全メモリ、ピーク、ESP32 の使用量は測りません。端末で一括計測する時もメモリ列は参考値を使います。時間と RTF は計測済みのモデルだけを切り替え、参考値で穴埋めしません。

## 波形と計測

- [render.mjs](../render.mjs) が実際の合成と認識を担当します。短い日本語の一文が対象です。例文は固定の読みを持ちます。漢字の読みを mame-yomi で求め、各エンジンに共通のかなを渡します。句読点は取り除きます。読み上げに使用する読みは再生中の欄に表示します。アクセント処理や発話長には各実装の違いが残ります。
- 再生時の音量だけを調整します。ゲインは文ごとの定数で、RMS 0.107、ピーク 0.93、増幅上限 8 倍の最小値です。「この声を認識」はゲインを掛ける前の波形を 16 kHz に変換し、前後に各 240 ms の無音を追加します。ファイルやマイク録音は 16 kHz モノラルのみへ変換します。最初は chibi-asr 12層と Ralomi で自動認識し、同じ PCM で他の認識器も試せます。
- 一括計測は各エンジンを初期化してから同じ入力で1回ウォームアップ、続く3回の合成の中央値を記録します。RTF の分母は最後の出力の長さです。個別の再生では初回の1回分を表示します。ブラウザの performance.now() の精度・負荷・実装言語による差があります。漢字からの共通の読み変換、通信、初期化、音声再生は含みません。エンジン内の韻律処理や前処理は含みます。
- 1 KB = 1,000 B。大きさは配布された音響データで、復号後のサイズや RAM 使用量ではありません。実機版のフラッシュ試算は引き続き MiB 表示です。
- [Three.js](../../demo/licenses/three.txt) で部屋の表情を動かします。[既存の部屋](../../demo/src/room.js)を src/scene.sh でまとめたのが scene.mjs です。3D 非対応の端末でも再生ボタンは使えます。

## 取得元と変更点

[上流のコミット](../voices/versions.json) を固定しました。フォルダごとにライセンスと権利表示を同梱しています。オリジナルのコードは [Apache-2.0](../../demo/licenses/LICENSE) です。以下は各音響データのバイト数です。

| 系統 | 話者 | バイト | 読み込み方 |
| --- | --- | ---: | --- |
| kome-30k 実機版 | mio | 97,952 | 試作113で再蒸留した重み |
| mame × chibi | mio | 844,944 | v0.9 系、エンコーダーと蒸留デコーダー |
| chibi-tts 蒸留版 | mio | 2,248,384 | v0.6 系、あいろぐさんの蒸留方式 |
| chibi-tts 原版 | mio | 3,100,096 | [モデル](https://huggingface.co/simulacra-inc/chibi-tts/tree/f1d97065f3bd87586e2af41aef24e9acc8569c95) の INT4 と [chibi-runtime 0.4.0](https://www.npmjs.com/package/chibi-runtime/v/0.4.0) の SIMD Wasm。mame の音素をシンボル名で対応付け |
| mame-tts | mio | 201,735 | 4話者を持つ上流の音響ファイルから mio を指定。英語の読みは含まない |
| kome-tts | mio | 15,808 / 30,368 / 58,948 | 公式 standalone と3種の圧縮データ。標準版は ios/App/Data/voice.lzma |
| awa-tts | 専用音声 | 2,016 / 754 / 500 / 252 | 公式 web/ の Wasm と音響ファイル。カタカナを直接入力 |
| tsubu-tts | ささやき | 505 | sasayaki.tsubu と公式 JS。末尾に ES モジュール用の export を追加 |
| Koyori-TTS Nano | Koyori | 166,953 | 公式 docs/assets/nano.js から Wasm を抽出。話者ヘッダーの整列用余白を除く配列合計（int8 133,441個、float 8,378個）。64音素まで |
| Koyori-TTS Pico | Koyori | 996 | 公式のエンジン・かな入力と pico.bin |
| Koyori-TTS Zero | Koyori | 28,283 | 上流のモデルカード記載の話者データ。ホスト向けソースをシリアル入出力からメモリ受け渡しに変更し、Wasm で16 kHzの信号を生成 |
| sanoTTS-jp v4 | つくよみちゃん | 654,032 | v1.0.0 公開の INT8 モデルと C 実装。22,050 Hz |

### sanoTTS-jp のモデルと生成音声

[試聴](https://ochisamu.github.io/stackchan-offline-talk/lab/?voice=sano)には[つくよみちゃんコーパス（CV.夢前黎）](https://tyc.rei-yumesaki.net/material/corpus/)に由来する公開音声を使います。[クレジットとソース](../voices/sanoTTS-jp/README.md)・[モデルの条件](../voices/sanoTTS-jp/LICENSE-MODEL.md)・[出力音声の利用条件](../../demo/licenses/VOICE_TERMS.md)をご覧ください。

上流のかな変換とストリーミング合成を Wasm で実行し、全チャンクの波形をまとめて再生します。話速は上流の既定値です。初めて使うときに出力条件を表示します。試聴と「この声を認識」での再生には共通の3Dプレーヤーを使います。スタックチャンはつくよみちゃんの声を聞く動きで再生音に反応します。通常画面とミニプレーヤーの両方に音声の出典を表示します。一括計測の対象ですが、mio だけを対象にした詳細比較には含めません。

### Koyori のモデルと生成音声

音声合成：Koyori-TTS（Koyori）。3種とも yossy さんの各プロジェクトから取得しました。モデルデータには [Koyori Model License 2.0](../voices/Koyori-TTS-Nano/LICENSE-model.md) と [Koyori Voice Terms 1.0](../voices/Koyori-TTS-Nano/speakers/koyori/NOTICE.md) が適用されます。生成音声の素材配布・声質の再提供・なりすまし等は禁止されています。モデルの次の配布先でも同条件を継承し、必要な権利表示・規約を同梱し、変更点を明示してください。[Nano](../voices/Koyori-TTS-Nano/THIRD_PARTY_NOTICES.md)・[Pico](../voices/Koyori-TTS-Pico/THIRD_PARTY_NOTICES.md)・[Zero](../voices/Koyori-TTS-Zero/THIRD_PARTY_NOTICES.md)。Tatoeba の帰属一覧は Nano と Pico の speakers/koyori/tatoeba.tsv にあります。

### テスト

README の静的サーバーと Playwright の設定を使い、lab から実行します。

~~~sh
node src/profile.cjs http://127.0.0.1:8047/lab/ /tmp/profiles.json
node src/studio-test.cjs
node src/smoke.cjs
sha256sum -c SHA256SUMS
~~~

再ビルドする場合は bash src/scene.sh と python3 voices/Koyori-TTS-Zero/build.py /path/to/clang を使用します。Zero は Wasm ターゲットと wasm-ld を含む clang を使います。
