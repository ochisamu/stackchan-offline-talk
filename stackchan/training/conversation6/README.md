# 「眠いけど話そう」と「眠いからまた今度」

[前回](../conversation5/)のモデルは「きょうはねむいけどきみともうすこしはなそう」に「ねむいんだね。すこしやすもお」と答えた。同じ眠い話でも、まだ話したい場合もあれば、そろそろ終わりたい場合もある。

そこで、[文の一部を変えて学習する研究](https://arxiv.org/abs/2012.10040)をヒントに、前半を共有して後半だけ変えた[学習例](patterns.tsv)を手で作った。例えば「公園から帰ってきたら」のあとに「喉が渇いた」と「疲れた」を続けた。9通りの追加学習と重みを混ぜた候補を比較し、2つの重みを3対1で混ぜてから量子化した。実機で使うのは単一の W8A8 モデル（3,074,496 バイト）。入力の振り分けや返事の差し替えはない。[学習元と利用条件](../SLM-LICENSE.md)

## 目標の返事との一致数

| 入力 | 前回 | 今回 |
| --- | ---: | ---: |
| [開発用20問](probes.tsv) | 11 | 18 |
| [選定後の別の言い回し27問](held.tsv) | 16 | 25 |
| 上の27問を合成音声3種類で読み、認識結果を入力した81件 | 54 | 76 |
| 前回の別の言い回し23問 | 20 | 23 |
| 前回の合成音声69件の認識文 | 59 | 69 |
| 以前の開発285問 | 194 | 204 |
| 長音表記255問 | 171 | 171 |
| 以前の開発・選定76問 | 74 | 72 |

選定後に作った27問は追加学習の展開文と重複なし。学習例と同じ話題を含み、事前学習全体との重複は未確認。テキストはPCのCデコーダを使い、句読点と空白を除いて比較した。音声は Windows の Ayumi、Ichiro、Haruka で読み上げ、PCで発話検出と認識を通して生成したかなを比較した。81件とも認識文は両版で同じ。返事の一致は一つの目標例との比較で、自然さやマイクの認識率は評価していない。

「ゆうべはさびしかったけどいまはもうへいきだよ」に「よかった。ほっとしたよ」と答えた。一方、「ねえがっこうであったこときいてくれない」に「うん。またあとでね」と返した。誘いかけに含まれる否定形がまだ苦手な例がある。

## 再現手順

前回と同じCUDA環境で、前回の重みを .cache/conversation5/train/560 に置いて実行する。両方とも480ステップの重みを使う。学習率が総ステップ数によって変わるため、最初の学習は560ステップに設定する。

```sh
t=stackchan/training/conversation
base=.cache/conversation5/train/560
out=.cache/conversation6
tok=.cache/stackchan-slm-v4/data-4/tokenizer.json
python3 "$t/adapt.py" .cache "$out/paired" --endings paired --listening --stories --follow "$base" \
  --stage 2 --broad --contrast --steps 560 --seed 292 --lr .00006 --retain 4 --replay-ce .65
python3 "$t/adapt.py" .cache "$out/all" --endings all --listening --stories --follow "$base" \
  --stage 2 --broad --contrast --steps 480 --seed 298 --lr .00006 --retain 4 --replay-ce .65
python3 tiny_lm/blend_bpe.py --parent "$out/paired/480/model.safetensors" \
  --tuned "$out/all/480/model.safetensors" --alpha .25 --tokenizer "$tok" --out "$out/packed"
for split in dev held; do
  python3 "$t/score.py" "$out/packed/model.bin" .cache/jmicro-current-native "$split" --endings
done
python3 stackchan/training/token_hints.py "$out/packed/model.bin" --tokenizer "$tok" > "$out/token_hints.h"
```

再学習した model.bin と実機用の重みがバイト単位で一致した。PCでは343問、2,413トークンで先読みを使った生成と逐次生成が一致した。

## 実機の速度

USBで同じ76問を1回ずつ入力し、実機の返事がPCと一致することを確認した。入力処理と生成の合計は平均279.3 msから279.3 ms、中央値251 msから251.5 ms。保存音声「今日は疲れました」を実時間で入力したとき、発話終了判定から最初の再生キュー投入までは前回858 ms、今回は3回とも857 ms。音声合成のRTFは0.2056。判定前の無音待ちとスピーカーから音が出るまでの時間は含まない。
