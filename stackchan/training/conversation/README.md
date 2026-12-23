# スタックチャンに呼びかけたときの返事を学習する

「すたっくちゃん」に「ざんねんだったね。またちょおせんしよお」と返していた。開発版は本体の対話モデルを追加学習し、「はあい。どうしたの」と返すようになった。「いっしょにあそぼう」には「いいよ。なにしてあそぶ」と答える。

固定の質問応答表や生成後の書き換えは使わない。旧版 v5 と同じ約291万パラメータ、3,074,496 バイトの W8A8 モデルを1つだけ使う。[モデルの出典と利用条件](../SLM-LICENSE.md)

## 比較

[質問](probes.tsv)は開発20問、別の表現24問。目標は [patterns.tsv](patterns.tsv) の各話題の答えで、句読点と空白を除いて比較する。同義でも言い方が違えば不一致になる。24問の入力は今回追加した訓練例にも、再学習に使った従来の配列にも同じものがない。一般の会話の正答率や、初めての話題への対応力を示す数字ではない。

| 測定 | 変更前 | 追加学習後 |
| --- | ---: | ---: |
| 開発20問の一致 | 4 | 19 |
| 別の表現24問の一致 | 6 | 20 |
| 既存の名前訂正と日常会話44問の一致 | 26 | 29 |
| K151 の SLM 推論時間（開発20問と別表現24問の平均） | 356.6 ms | 294.3 ms |

K151 で LMBENCH を各問1回ずつ実行。入力処理と生成時間の合計で、マイクと音声合成の時間は含まない。44問とも各版のPCのCデコーダと実機で出力が一致した。返事や予測候補が変わるので、「いっしょにあそぼう」は249 msから351 msに延びた。一方、実機で「どれくらいのあいだきいてくれる」に「はなしおわるまできくよ」と答えた。まだ「ねえすたっくちゃーん」に眠気の話を返すことがあり、操作案内にも誤りが残る。

v5 の出力分布から離れすぎないよう、以前の会話や名前の訂正を混ぜて学習した。3組の学習条件を試し、開発用の質問と以前の評価を見て、最初の2組の重みを等分に平均した。最終モデルの出力から次のトークンの候補を作り直した。入力に使ったのは単語の組み合わせと各話題の訓練用の問い。候補を採用するのはその位置でモデル自身が同じトークンを選んだときだけ。262問で逐次生成と比較し、2,034トークンが一致した。

## 再現手順

[v5 の準備](../corrections/RESULTS.md)を済ませた CUDA 環境で、リポジトリのルートから実行する。学習時は RTX 5060 Ti、PyTorch 2.14.0。実行環境によって重みに差が出る場合がある。

```sh
c=.cache
t=stackchan/training/conversation
out=$c/adapted
tok=$c/stackchan-slm-v4/data-4/tokenizer.json
python3 "$t/adapt.py" "$c" "$out/first" --stage 1
python3 "$t/adapt.py" "$c" "$out/second" --stage 2 --seed 911 --lr .000045 --retain 5
python3 tiny_lm/blend_bpe.py --parent "$out/second/640/model.safetensors" \
  --tuned "$out/first/320/model.safetensors" --alpha .5 --tokenizer "$tok" --out "$out/packed"
python3 "$t/score.py" "$out/packed/model.bin" "$c/jmicro-current-native" test
python3 stackchan/training/token_hints.py "$out/packed/model.bin" --tokenizer "$tok" > "$out/token_hints.h"
```

候補表の生成は採用したモデルの SHA-256 を照合する。再学習で重みが変わったときは評価後に生成スクリプトの照合値を更新する。配布 ZIP v0.5.0 の model.bin は追加学習前の重み。
