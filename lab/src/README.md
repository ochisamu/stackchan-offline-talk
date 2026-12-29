# スタックチャンの音声ラボ

[音声ラボを開く](https://ochisamu.github.io/stackchan-offline-talk/lab/) · [3Dの部屋](https://ochisamu.github.io/stackchan-offline-talk/demo/) · [本体プロジェクト](https://github.com/ochisamu/stackchan-offline-talk)

[試聴画面の使い方と17種類のモデルの出典](VOICES.md)をまとめました。好きな一文を入力して、同じ読みで声を聴き比べられます。

## マイクの自動停止

「音声認識」の一覧でマイクを押すと、前の音声が残っていても新たに録音し、選んだモデルだけで認識します。録音中にもう一度押すと、そこまでの声で認識します。同じ音声をほかのモデルで試すには、マイクの左にあるモデル名を押します。上部の「録音する」では chibi-asr 12層と Ralomi を試せます。

「音声認識」と詳細比較の「録音する」を押すと、発話の終わりを検出して認識に進みます。長く間を置くときは「話し終わったら自動で停止」を外してください。録音中でも「停止して認識」を押せます。録音は最長約12秒です。録音中にタブを離れると破棄します。

[record.mjs](../record.mjs) は AudioWorklet から 16 kHz モノラルの音声を20 msずつ受け取ります。[libfvad v1.0](https://github.com/dpirch/libfvad/tree/v1.0) と[部屋の発話区間検出](../../demo/src/utterance.hpp)を使い、冒頭は最大800 msさかのぼり、最後の音声の後ろに最大280 msの余白を残します。検出の待ち時間は通常約1.1秒、短い発話では約1.4秒です。一定の雑音だけで録音が終了しないように開始後の音量変化も確認します。端末や音の状態によっては、無音が続くまで止まらないことや、途中で区切られることがあります。

自動停止を外した場合や AudioWorklet・VAD を読み込めない場合は MediaRecorder を使います。音声ファイルと「この声を認識」の入力は変更していません。認識時間の計測には発話終了の判定時間を含めません。検証には Playwright で合成音声のみを使います。

~~~sh
node src/vad-test.cjs http://127.0.0.1:8047/lab/
~~~

## 実機向けの詳細比較

[詳細比較](https://ochisamu.github.io/stackchan-offline-talk/lab/compare.html)では認識7種と実機向けの合成3種を組み合わせ、2つの構成を比べられます。「声で試す」では入力した文を各 TTS で合成し、一方の波形を両 ASR に渡せます。マイクや音声ファイルでも同じ比較ができます。録音・入力文を送信する機能や保存する機能はありません。構成リンクにはモデル名、容量オプション、タブのみが入ります。

## 何を測っているか

- [基準値](../reference.json) は Linux x64 上のヘッドレス Chrome 137 で、公開ファイルを実行して取得しました。「この端末で測る」で同じ手順を実行できます。最初に開くときは集計済みの JSON だけを読み、モデルは必要になった時点でダウンロードします。
- [6文と正解のかな](../core.mjs) を固定。3種類の mio で合成し、各文の最後の出力を 24 kHz から 16 kHz に変換して前後に 240 ms ずつ無音を追加します。ASR 間で同じ18本を共有します。短文6種類で同じ話者のため、一般的な認識性能や人間の発話での精度の指標にはできません。
- 1スレッドの Wasm SIMD でモデルごとにウォームアップを1回。合成は3回、認識は2回の処理時間の中央値を各入力について取り、その平均を表示します。RTF は中央値の合計を音声長の合計で割ります。測定対象は C++ の合成・認識呼び出し部分です。Wasm 起動・モデルの取得と初期化・漢字の読み変換・再生・対話・VAD は含みません。声で試す場合はウォームアップなしの1回で、同一モデルは出力を共有します。
- 文字誤り率はかなを NFKC 正規化し、ひらがなにそろえ、句読点等を取り除いた後に計算します。各文の編集距離の合計を正解の文字数合計で割ります。表記違いや長音も残ります。
- Wasm のメモリは測定後の sbrk(0)。モデル、固定配列、スタック予約、ヒープ終端までを含みます。線形メモリ全体や JS ヒープ、ブラウザのプロセス使用量、実機の内部 RAM・PSRAM とは異なります。各エンジンを順にロードして計測します。
- Flash は試作113をベースに 16 MiB に対して計算。アプリ 2,096,144 B と先頭領域 65,536 B、対話 3,145,648 B、追加対話 2,520,896 B、呼びかけ重み 136,400 B に各モデルを加算します。呼びかけは Web 用に抜き出した重み。実機の配置、空き領域の断片化、テストデータ、別ビルドでのコード増減は再現しません。kome の読み領域は実機用の 174,976 B。旧2種は励振用の表を加えた 568,192 B で、ブラウザでは3種とも後者を読み込みます。Web 専用の漢字読み変換は計算外です。
- 実機欄は K151 診断記録の発話終了判定後の待ち時間 END_WAIT と min_psram を掲載。4＋6 は p39gprofdiag、4＋9 は p40mix、9 は p40single、12 は p43new の 37clear / 37long。各1回です。12層の処理区間は 1,960 / 2,100 ms、他は 2,160 / 2,300 ms。12層の時間は別試作のため、公開記事の値とは区別してください。日本語 FLEURS 238件と短文382件は [9層比較](https://github.com/ochisamu/stackchan-offline-talk/blob/main/stackchan/asr_s3/distill/NINE.md) と [12層初回](https://github.com/ochisamu/stackchan-offline-talk/blob/main/stackchan/asr_s3/distill/FULL12.md) の PC 評価です。

## 配布物と変更点

プロジェクト独自部分は [Apache-2.0](../../demo/licenses/LICENSE) です。[NOTICE](../../demo/licenses/NOTICE) と[各プロジェクトのクレジット](../../demo/credits.html)も参照してください。音声ラボは試作113の[ブラウザ向けソース](../../demo/src/firmware/stackchan)に Wasm 用エントリポイントと測定処理を追加しています。モデル・Wasm の [SHA256SUMS](../SHA256SUMS) を同梱しています。

| ASR | 構成と由来 | バイト |
| --- | --- | ---: |
| Ralomi | 旧実機版の stream100（W16A16、990k ステップ） | 4,334,768 |
| 4層 | v0.6.0 の蒸留モデルのみ。20フレーム単位 | 3,842,032 |
| 6層 | 同梱の前半6層のみ | 5,518,576 |
| 4＋6層 | v0.6.0 の duo20。重みを一部共有 | 5,858,160 |
| 9層 | 前半6層を固定し、後半3層を蒸留した試作から分離 | 8,033,392 |
| 4＋9層 | 4層の先行判定と9層での再判定を組み合わせた試作 | 8,372,992 |
| 12層 | 試作113。エンコーダー3ビット、前処理4ビット | 8,287,216 |

[Ralomi](https://huggingface.co/ayousanz/ralomi/tree/2f9f750bea1009a6766b93a1e03318213245a2f6/esp32s3) は ayousanz さんの ESP32-S3 向けモデル（[Apache-2.0](ralomi/LICENSE)、[NOTICE](ralomi/NOTICE)）です。配布時の ESP-DL ファイルを再量子化せず使います。990k は学習ステップ数で、モデルは約205万パラメータです。

- [generate.py](ralomi/generate.py) がビルド時に [ESP-DL](../../demo/licenses/esp-dl.txt) のグラフと重みの位置を読みます。[voice.cpp](ralomi/voice.cpp) はブラウザ向けの整数演算と FFT を使用。16 kHz の入力を最大100フレームずつ特徴量に変換し、40 ms ごとに8行分の履歴を更新します。録音終了後に実行し、入力ごとに状態をリセットします。
- [旧実機版](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.4.0/ralomi) の特徴抽出・モーラ事前分布・CTC ビーム探索と、配布元の語彙を使用。丸めや FFT の差により実機と認識が異なる場合があります。フラッシュ試算は共通のアプリ領域を仮定し、旧版専用コードの差分は含みません。実機の同条件の記録がないので実機欄には追加していません。

残りの6構成は [simulacra-inc の chibi-asr と nnn112358 さんの移植](../../demo/licenses/chibi-asr-NOTICE.md)がベースです。[Apache-2.0](../../demo/licenses/chibi-asr-LICENSE.txt)。4・6・9層は既存の組を再パックしました。4層と組み合わせる場合、2.5秒を超える入力は深い方を使用し、短い場合は確信度や語尾によって再判定します。旧ファーム全体を復元するものではありません。蒸留と評価には [Google FLEURS 日本語版](https://huggingface.co/datasets/google/fleurs)（[Conneau ほか 2022](https://arxiv.org/abs/2205.12446)、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）の音声の加工、切り出しや合成を使用しています。元の音声や文章は配布しません。

| TTS すべて mio | 構成 | 音響重みのバイト |
| --- | --- | ---: |
| chibi-tts | v0.6 系。あいろぐさんの蒸留方式 | 2,248,384 |
| mame × chibi | v0.9 系。mame エンコーダーと既存の蒸留デコーダー | 844,944 |
| kome-30k | 試作113の純 kome。mio で再蒸留 | 97,952 |

- [chibi-tts と変更点](../../demo/licenses/chibi-NOTICE.md)、[あいろぐさんの chibi-tts-esp32](https://github.com/Corvelis/chibi-tts-esp32) と [NOTICE](classic/student/NOTICE)。旧版の推論は [bb71e30](https://github.com/ochisamu/stackchan-offline-talk/tree/bb71e30/stackchan/chibi) から必要なコードを抜き出しました。
- [shunmoridev さんの mame-tts](../../demo/licenses/mame-tts/NOTICE) はハイブリッドのエンコーダーと、任意入力の漢字読み変換に使用します。[sizumita さんの LexiBit-Yomi](../../demo/licenses/LexiBit-Yomi.md) は各モデルのかな入力からの韻律処理で使用します。
- [kome-tts](../../demo/licenses/kome-NOTICE.txt) と[試作113の移植・変更履歴](../../demo/licenses/CHANGES-113.md)。推論モデルは部屋と共通です。

## 再実行

gh-pages ブランチのルートを起点にします。ビルド済みの Wasm を含むため、見るだけなら静的サーバーで動きます。マイクは HTTPS または localhost で使えます。

~~~sh
python3 -m http.server 8047 --bind 127.0.0.1
~~~

別のシェルで実行します。Node.js、Playwright と Chrome を使用します。Chrome の場所は CHROME で変更できます。smoke.cjs は仮想マイクと無音 WAV を使います。

~~~sh
npm ci --prefix demo/src
export NODE_PATH="$PWD/demo/src/node_modules"
cd lab
sha256sum -c SHA256SUMS
node src/ralomi-test.mjs
node src/studio-test.cjs
node src/smoke.cjs
node src/measure.cjs http://127.0.0.1:8047/lab/ /tmp/lab-reference.json
~~~

再ビルドする場合は Emscripten の環境を有効にし、lab で以下を実行してください。split.py は配布済みのペアから単独モデルを生成します。

~~~sh
python3 src/split.py assets/asr46.bin assets/asr49.bin
bash src/build.sh
FVAD=/absolute/path/to/libfvad-1.0 bash src/build-vad.sh
bash src/ralomi/build.sh
bash voices/sanoTTS-jp/build.sh
~~~
