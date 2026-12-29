# スタックチャンの部屋

[体験版を開く](https://ochisamu.github.io/stackchan-offline-talk/demo/)

頭をタップするか、マイクボタンから話しかけてください。耳のボタンは「スタックちゃん」の呼びかけ待ちです。マイクを許可しなくてもキーボードからかなで会話できます。ドラッグで視点移動、ピンチまたはホイールで拡大、月のボタンで夜になります。

## 処理と実機との差

- 公開ファーム v0.9.0 のモデルを利用。音声入力を 16 kHz、20 ms にそろえ、WebRTC VAD と端末側の改良版の終端検出器で区切ります。12層の chibi-asr、対話モデル、LexiBit-Yomi、mame / chibi ハイブリッドの mio 合成を単一の Web Worker 内で実行します。Web Speech API、録音済み返答、外部推論サーバーは使いません。
- 呼びかけは ASR のかな出力でチェック。実験中の専用ウェイクモデルは含みません。権限の許可後、通常の会話では発話の処理後にマイクを解放し、呼びかけ待ちではボタン解除または非表示まで維持します。
- 実機に近いテンポは、短文での端末計測を参考にした演出です。マイク発話の長さは認識後の文字数から概算しています。ブラウザ最速では追加の待機はありません。音声は24 kHzで全文合成してから再生します。WebAssembly SIMD、WebGL 2、マイクには HTTPS か localhost が必要です。
- 音量と口の開きは再生中の波形に同期。顔の寸法やまばたきのタイミングは実機版を参考にしました。本体と部屋は Three.js の形状と手続き的テクスチャで描画します。

## ビルド

1. [アプリ本体](https://github.com/ochisamu/stackchan-offline-talk/tree/bb71e304aaf14ae8cb0a3e30790ba10c8556437c) のルートに、このディレクトリを browser として置きます。Node.js 22、Emscripten 7.0.5、libfvad v1.0 を使用。libfvad は stackchan/CMakeLists.txt と同じ版です。
2. v0.9.0 のファーム ZIP を展開。以下の RELEASE は SHA256SUMS と model.bin があるディレクトリです。公開用に生成した領域のみを読み込みます。認識モデルは4領域を元の順番で連結し、読み領域のファイル名をPC用ローダーに合わせます。
3. emsdk_env.sh を読み込んだシェルで以下を実行します。出力先を既存の Pages の demo にすれば上位の動画ページに戻れます。

```sh
cd browser
npm ci
export FVAD=/absolute/path/to/libfvad-1.0
export RELEASE=/absolute/path/to/v0.9.0
export OUT=/absolute/path/to/pages/demo
mkdir -p "$OUT"
bash package-models.sh "$RELEASE" "$OUT"
bash build.sh "$OUT"
bash bundle "$OUT"
python3 -m http.server --bind 127.0.0.1 --directory "$OUT"
```

モデルと関連する表記は公開版 ZIP の LICENSE、NOTICE、licenses を参照。ブラウザ版の追加コードは Apache-2.0。Three.js と zlib の表示も同梱しています。

ブラウザでの回帰試験は上記サーバーを起動した状態で、別のシェルから browser で `CHROME=/usr/bin/google-chrome node smoke.cjs` を実行してください。テスト用の仮想マイクを使います。
