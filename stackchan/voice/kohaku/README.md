# StackChan用コハク音声

CharaDockのコハクを参照して調整した、ESP32-S3で動くsanoTTS-jp v4の実験モデルです。学習にあみたろの声素材工房の音声データを使用しています。[声素材の利用規約](https://amitaro.net/voice/voice_rule/)・[sanoTTS-jpモデル利用条件](https://github.com/ayutaz/sanoTTS-jp/blob/v1.0.0/LICENSE-MODEL.md)

## 開発時の試聴と実機

`StackChan-Kohaku.mp3` （開発時の試聴ファイル。公開版には含まれません）は、本体と同じW8A8ストリーミング合成をPCで実行して作った試聴です。「スタックチャンだよ。よろしくね」「おつかれさま。少し休もうね」の順で再生します。

`kohaku-int8.bin` は654,032バイトのSAAN v2モデルです。SHA-256は `92d0de5e39a99a7c0935feeab8bdd07888a1239e7e3508081540de5a988e5d43`。本プロジェクトの16 MiB K151オフライン会話ファームでは `tts` 領域の `0x910000` に書き込みます。接続したK151で書き込み後のハッシュ検証に成功し、名前の質問と保存音声による会話で、44,544サンプルと44,800サンプルの再生完了を確認しました。22,050 Hz、音量200/255です。開発時の試聴と実機のサンプル数も一致しています。

## 話速と音質の調整

K151の再生速度は22,050 Hzです。音素の長さ倍率を1.18から1.52に上げ、6文の平均発話時間が1.82秒から2.34秒になりました。同じ6文をCharaDockのIrodoriで読むと平均2.96秒です。名前の返答は1.53秒から2.02秒、「おつかれさま。すこしやすもおね」は1.57秒から2.03秒になりました。調整はアプリに実装しました。

合成後のPCMで声の周期を調べ、周期が安定している部分では過去2周期の信号を混ぜます。音量の小さい区間には緩やかに減衰をかけています。同じ話速・同じ6文の処理前後を比較すると、ピーク電力から27 dB以上低い10 ms区間では平均5.9 dB下がり、ピークから13 dB以内の区間の差は平均0.09 dBでした。Praatの調波対雑音比は前版11.6 dBから今回15.5 dBになりました。いずれもC実装の出力波形による測定です。実機では会話からスピーカー再生完了までを確認しました。

## 学習と評価

- CharaDockで実際に選択されていたIrodori v4.1 Small MF（FP16、speech.cpp v0.11.0、参照モード）で78文を生成しました。参照ファイルは `builtin-kohaku.wav`、指示は「自然で明瞭な日本語。落ち着いた親しみやすい口調で話す。」です。
- 61文（生成音声で約128秒）で学習、8文で検証、6文で試聴・評価しました。音声が短すぎた1文と、音素への時間割り当てに無理があった2文を除外しました。
- 元のsanoTTS-jpの音素変換・長さ予測・音響モデルを使い、デコーダーを追加学習しました。生成音声と元音声を時間方向に整列し、音のスペクトル、声の周期、話者の特徴量を使って合わせました。検証用8文で選んだ割合で、学習後デコーダー72%と元デコーダー28%を混ぜてINT8に書き出しました。
- 初版の設定で学習に使っていない6文を本体と同じC実装で合成。独立したCAMPPlus英語モデルで測ったコハクの参照録音との平均コサイン類似度は、従来0.540、今回0.637、Irodoriの出力0.659でした。同じ文章のIrodori音声との類似度は従来0.470、今回0.594でした。これらは機械評価で、声の一致率を示す数字ではありません。
- この6文の有声音の基本周波数は、各文の中央値の平均で、Irodoriが280 Hz、初版が340 Hz、話速・ノイズ調整後は324 Hzでした。声は高めで、長い文や一部の子音には聞き取りにくさが残ります。Whisper smallは「赤い風船がふわっと飛んでいったよ」「そっか、ちょっと休もうか」を読み取りました。「窓の外に、小さな鳥がいるね」には複数の誤認識がありました。

## 再現

リポジトリのルート で実行します。WindowsにはCharaDockが使用するローカルの音声モデルとWindows Node、WSLにはCコンパイラとCUDA版PyTorch、NumPy、SciPy、soundfile、praat-parselmouthが必要です。評価にはonnxruntimeとkaldi-native-fbank、同プロジェクトのRalomiモデルも使用します。

```sh
K=stackchan/voice/kohaku
W="$PWD/.cache/kohaku-sano"
PROFILE=/mnt/c/Users/YOUR_USER/AppData/Roaming/charadock
CHARADOCK="$HOME/workspace/avatar_codex"
bash "$K/prepare.sh"
'/mnt/c/Program Files/nodejs/node.exe' "$(wslpath -w "$PWD/$K/generate.cjs")" \
  "$(wslpath -w "$CHARADOCK")" "$(wslpath -w "$PROFILE")" "$(wslpath -w "$W/teacher")"
python "$K/adapt.py" --reference "$PROFILE/irodori-voices/builtin-kohaku.wav"
python "$K/evaluate.py" "$PROFILE/irodori-voices/builtin-kohaku.wav"
```

## 音声の帰属

**学習データ：あみたろの声素材工房（https://amitaro.net/）**

コハク版のモデルは本プロジェクトが制作しました。あみたろ氏本人の制作物ではありません。

コハクの参照音声はあみたろの声素材工房の `rusuden_02` です。CharaDock内の参照音声を用い、Irodoriで生成した学習音声と元の参照音声から特徴を学習しています。試聴はStackChanの発話例です。[あみたろの声素材工房](https://amitaro.net/)・[音声モデルの利用・共有条件](https://amitaro.net/voice/voice_rule/)

ベースモデルにはフリー素材キャラクター「つくよみちゃん」（© 夢前黎）の音声データが使用されています。コハク版はこのモデルの改変物です。元モデルの帰属と条件は `NOTICE-sanoTTS.txt` と `LICENSE-MODEL.md` に記載しています。ベースモデルの四つの禁止事項をこの派生物にも適用します。[モデル原本](https://github.com/ayutaz/sanoTTS-jp/releases/tag/v1.0.0)・[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)
