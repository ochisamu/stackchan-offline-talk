# 褒め言葉や久しぶりの挨拶への応答を学習する

[前回の追加学習版](../conversation/)から重みを引き継いだ。新しく「かわいい」「好き」「久しぶり」などの短い声、否定形、呼びかけを組み合わせた。前回の会話例、元の v5 が学習に使った名前訂正と日常会話も混ぜた。

会話には約291万パラメータの単一モデルを使う。応答表も生成後の置き換えも使わない。語彙を含む重みは 3,074,496 バイトで、SHA-256 は `08d5dcff99db63b135715cca5e77a0593e0b28f1ec99910872a036e0b3841519`。[学習元と利用条件](../SLM-LICENSE.md)

## 比較

学習範囲、言い回しの数、旧モデルの出力分布を維持する損失の重み、旧モデルとの混合比を変えて比較した。[開発と選定に使った32問](probes.tsv)と、モデル決定後に作った[別の言い回し17問](held.tsv)を区別した。後者は20問のうち学習用に展開した表現と重なった3問を除いたもの。PCで実機と同じ形式の重みを読み、Cデコーダが生成した返事と目標文を句読点・空白を除いて比較した。

| 設問 | 前回 | 今回 |
| --- | ---: | ---: |
| 選定後の17問 | 3 | 14 |
| 今回の開発・選定32問 | 1 | 29 |
| 前回の開発・比較44問 | 39 | 44 |
| 既存の名前訂正と日常会話44問 | 29 | 28 |
| 以前の開発285問 | 193 | 188 |
| 以前の長音表記255問 | 163 | 161 |

会話には自然な答えが何通りもある。完全一致は意図の理解や自然さを直接測った値ではない。「そういうのあんまりすきじゃないよ」に操作説明を返すなど、否定や話題を取り違える例が残る。

## 再現

前回の学習結果を .cache/adapted/packed に置き、同じ CUDA 環境で実行する。採用したモデルは640ステップの結果を95%、元のモデルを5%にして混合したもの。候補表の生成は採用版のハッシュを照合する。

```sh
t=stackchan/training/conversation
base=.cache/adapted/packed
out=.cache/conversation2
tok=.cache/stackchan-slm-v4/data-4/tokenizer.json
python3 "$t/adapt.py" .cache "$out/train" --stage 2 --follow "$base" --broad \
  --seed 214 --lr .000055 --retain 4 --steps 640
python3 tiny_lm/blend_bpe.py --parent "$base/model.safetensors" \
  --tuned "$out/train/640/model.safetensors" --alpha .95 \
  --tokenizer "$tok" --out "$out/packed"
python3 "$t/score.py" "$out/packed/model.bin" .cache/jmicro-current-native held --follow
python3 stackchan/training/token_hints.py "$out/packed/model.bin" --tokenizer "$tok" > "$out/token_hints.h"
```

## 実機での速度

前回の44問に今回の開発・選定32問を加えた。同じ K151 に各問を1回ずつ USB 経由で入力し、LMBENCH の入力処理と生成時間を足した。認識と音声合成は除く。76問平均は303.4 msから282.6 ms、中央値は265 msから251 ms。前回の44問だけなら平均294.55 msから284.4 ms。両版とも76問の出力はPCのCデコーダと一致した。

予測用のトークン集計では、規則で作った短い入力より実際の会話に近い訓練用の入力を重くした。集計を変える前は同じモデルで平均287.6 ms。「いっしょにあそぼう」は前回の351 msから243 msに縮んだ。「おはなししよう」は234 msから347 msに延びた。両方の返事が「いいよ。なに」で始まり、その次の候補が片方だけ当たるため。先読みは出力済みのトークンだけを使い、各候補をモデルで検証する。PCで311問、2,361トークンを逐次生成と照合した。
