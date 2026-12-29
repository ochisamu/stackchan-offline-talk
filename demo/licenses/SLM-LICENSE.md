# StackChan 対話モデル v5 のライセンスと学習元

本プロジェクトは、配布する `model.bin`（学習済み重みと同ファイル内の BPE 語彙・結合表）について、自ら許諾できる権利を **CC BY-SA 4.0** で提供します。配布・改変・商用利用が可能です。共有時には作者・出典・ライセンス・変更の有無を示し、改変版を公開する場合は同じライセンスの条件を引き継いでください。ファームコード、音声認識モデル、読み上げ音声にはそれぞれの条件が適用されます。[CC BY-SA 4.0 日本語概要](https://creativecommons.org/licenses/by-sa/4.0/deed.ja)・[ライセンス全文](CC-BY-SA-4.0.txt)

**モデルの帰属表示例**　StackChan 日本語対話モデル v5（ikai）、CC BY-SA 4.0。山下紗苗ほかの RealPersonaChat（CC BY-SA 4.0）を使い、日本語の読みへの変換、語彙学習、StackChan向けの追加学習と量子化を行いました。再配布の際は本ファイルを添付すると、次の出典と変更履歴も引き継げます。

| 学習元 | v5 との関係 |
| --- | --- |
| RealPersonaChat（山下紗苗、井上昂治、郭傲、望月翔太、河原達也、PACLIC 2023）。[使用版](https://github.com/nu-dialogue/real-persona-chat/tree/28d0b6b3865b29cabc26c230a2db37cdf315e937)・[原論文](https://aclanthology.org/2023.paclic-1.85/)・[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 親モデルの語彙・対話学習・意味蒸留。公開されたマスク済み対話を選別し、かなへの変換、発話ペア化、重複除去を行いました。話者プロフィール・IDは学習対象から除きました。 |
| OpenAssistant と LLM-jp の OASST1 日本語訳（Apache-2.0）。[原データ](https://huggingface.co/datasets/OpenAssistant/oasst1)・[LLM-jp 使用版と作者](https://huggingface.co/datasets/llm-jp/oasst1-21k-ja/tree/f05b5816a8c1ce8c1f5ae3cd87ae5a7b6409fea5) | 親モデルの日本語かな事前学習。LLM-jp が英語サブセットを DeepL で翻訳したデータを使用しました。 |
| Qwen チームの Qwen3-4B-Instruct-2507（Apache-2.0）、Liang Wang ほかの multilingual-e5-small（MIT）。[Qwen 使用版](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)・[E5 使用版](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | 親モデルの学習時に、自作質問の言い換え候補と意味表現の教師として使用しました。 |
| 本プロジェクトの日本語会話例 | 日常の短い返答、StackChanの操作、呼び名の訂正を追加学習。2候補の重みを平均し、端末向けW8A8形式に量子化しました。 |

追加学習前の v5（v0.5.0 に収録）は 3,074,496 バイト、SHA-256 は `ff6c4c0c39f943d1fbd782f4acc329ae38ee9f558a1975768ba014af38f9aed7` です。[v5の学習・評価](corrections/RESULTS.md)

## v5 の追加学習版（v0.7.0）

v0.7.0 の model.bin は v0.6.0 のモデルに[夜のあいさつを追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation8/)したものです。ikai が作成した例文で2語分の埋め込みを更新しました。重み、語彙、先読み用の候補表は引き続き CC BY-SA 4.0 です。

## v5 の追加学習版（v0.6.0）

v0.6.0 の model.bin は下記の7回目の追加学習を反映した 3,074,496 バイトのモデルです。

[会話の追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation/)で作成した重みと先読み用の候補表も同じ CC BY-SA 4.0 で提供します。元のモデルに本プロジェクトの短い会話例を追加し、2つの学習結果を平均しました。モデルの SHA-256 は `b15cbbface8ad2c1c2ccd78e4f73f0a1a2fecfde9ea124782a7e68e48d5eb664` です。v0.5.0 配布時のモデルは変更していません。

[2回目の追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation2/)では、褒め言葉、否定、呼びかけと挨拶を追加しました。こちらのモデルとその出力から作った候補表にも同じ CC BY-SA 4.0 を適用します。モデルの SHA-256 は `08d5dcff99db63b135715cca5e77a0593e0b28f1ec99910872a036e0b3841519` です。

[3回目の追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation3/)では、試験前後の声かけや疲れ、眠気、否定の言い回しを追加しました。重みと先読み用の候補表は引き続き CC BY-SA 4.0 です。モデルの SHA-256 は `2ed7b50c8352531c467750d72a1fde28d5cbbdfaa697263ae2c2710be4562142` です。

[4回目の追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation4/)では、相談や近況、外出前後の話に応じる例を加えました。重みと先読み用の候補表は引き続き CC BY-SA 4.0 です。モデルの SHA-256 は `85d97cf927c09278daa17562c2e28710dba10d771b54e60a0d529d81f7e40be2` です。

[5回目の追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation5/)では、話を聞いてほしいとき、一人でいたいとき、安心したときなどの言い回しを追加しました。重みと先読み用の候補表は引き続き CC BY-SA 4.0 です。モデルの SHA-256 は `15e0e2d0733a99fecaee979a70e18d2757801339c728651e9bab911b451180a8` です。

[6回目の追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation6/)では、前半が同じでも文末で意図が変わる例を加えました。重みと先読み用の候補表は引き続き CC BY-SA 4.0 です。モデルの SHA-256 は `bb6aa5680a9b35026b68f601449b2339527ca69ba3f225fdb25d16952c495619` です。

[7回目の追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation7/)では、否定形の依頼と会話を断る表現などを加えました。重みと先読み用の候補表は引き続き CC BY-SA 4.0 です。モデルの SHA-256 は `38e334e6c2f868812f37035156ccb68729c72a7955aadea813ff4b686950c260` です。

## 先読み用の候補表

[`token_hints.h`](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/generated/token_hints.h) は上記のStackChan 日本語対話モデル v5 追加学習版（ikai）から作成し、同じCC BY-SA 4.0で提供します。v5の語彙を1つずつ、または決まった規則で2つ組み合わせて入力し、v0.6.0 では会話の入力例も使い、出力中のトークンの遷移を[集計](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/token_hints.py)しました。直前の1〜5個から次に出る頻度の高いトークンを予想します。長い文脈でも予想が同じなら、短い文脈の項目を共用します。候補はすべて端末上のv5で検証します。元の学習データの出典と変更履歴は上記のとおりです。

[区切り位置での反復と追加学習](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation9/)では、[夜のあいさつを学習した版](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation8/)に、体調や食事の表現などを加えました。重み共有の設計は [Meguru-30M](https://huggingface.co/alfredplpl/Meguru-30M) を参考にしました。学習済み重みと、モデル自身の出力から求めた先読み用の係数および候補表は引き続き CC BY-SA 4.0 です。

[反復回数を選ぶ版](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation10/)では前版から共有層を引き継ぎ、反復ごとの埋め込み、補正用の重みと回数の判定器を追加し、体調や会話の誘いと断りの例で追加学習しました。対話モデルとその出力から更新した先読み表は同じ CC BY-SA 4.0 です。

[追加反復を最大4回にした版](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.8.1/stackchan/training/conversation11/)では、前版に体調の変化や会話の誘いなどの例を加え、補正層と反復の判定器を学習しました。モデルは引き続き CC BY-SA 4.0 です。
