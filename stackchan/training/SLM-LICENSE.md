# StackChan 対話モデル v5 のライセンスと学習元

本プロジェクトは、配布する `model.bin`（学習済み重みと同ファイル内の BPE 語彙・結合表）について、自ら許諾できる権利を **CC BY-SA 4.0** で提供します。配布・改変・商用利用が可能です。共有時には作者・出典・ライセンス・変更の有無を示し、改変版を公開する場合は同じライセンスの条件を引き継いでください。ファームコード、音声認識モデル、読み上げ音声にはそれぞれの条件が適用されます。[CC BY-SA 4.0 日本語概要](https://creativecommons.org/licenses/by-sa/4.0/deed.ja)・[ライセンス全文](CC-BY-SA-4.0.txt)

**モデルの帰属表示例**　StackChan 日本語対話モデル v5（ikai）、CC BY-SA 4.0。山下紗苗ほかの RealPersonaChat（CC BY-SA 4.0）を使い、日本語の読みへの変換、語彙学習、StackChan向けの追加学習と量子化を行いました。再配布の際は本ファイルを添付すると、次の出典と変更履歴も引き継げます。

| 学習元 | v5 との関係 |
| --- | --- |
| RealPersonaChat（山下紗苗、井上昂治、郭傲、望月翔太、河原達也、PACLIC 2023）。[使用版](https://github.com/nu-dialogue/real-persona-chat/tree/28d0b6b3865b29cabc26c230a2db37cdf315e937)・[原論文](https://aclanthology.org/2023.paclic-1.85/)・[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 親モデルの語彙・対話学習・意味蒸留。公開されたマスク済み対話を選別し、かなへの変換、発話ペア化、重複除去を行いました。話者プロフィール・IDは学習対象から除きました。 |
| OpenAssistant と LLM-jp の OASST1 日本語訳（Apache-2.0）。[原データ](https://huggingface.co/datasets/OpenAssistant/oasst1)・[LLM-jp 使用版と作者](https://huggingface.co/datasets/llm-jp/oasst1-21k-ja/tree/f05b5816a8c1ce8c1f5ae3cd87ae5a7b6409fea5) | 親モデルの日本語かな事前学習。LLM-jp が英語サブセットを DeepL で翻訳したデータを使用しました。 |
| Qwen チームの Qwen3-4B-Instruct-2507（Apache-2.0）、Liang Wang ほかの multilingual-e5-small（MIT）。[Qwen 使用版](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)・[E5 使用版](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | 親モデルの学習時に、自作質問の言い換え候補と意味表現の教師として使用しました。 |
| 本プロジェクトの日本語会話例 | 日常の短い返答、StackChanの操作、呼び名の訂正を追加学習。2候補の重みを平均し、端末向けW8A8形式に量子化しました。 |

対象ファイルは 3,074,496 バイト、SHA-256 は `ff6c4c0c39f943d1fbd782f4acc329ae38ee9f558a1975768ba014af38f9aed7` です。[v5の学習・評価](corrections/RESULTS.md)

## 先読み用の候補表

[`token_hints.h`](../generated/token_hints.h) は上記のStackChan 日本語対話モデル v5（ikai）から作成し、同じCC BY-SA 4.0で提供します。v5の語彙を1つずつ、または決まった規則で2つ組み合わせて入力し、出力中のトークンの遷移を[集計](token_hints.py)しました。直前の1〜5個から次に出る頻度の高いトークンを予想します。長い文脈でも予想が同じなら、短い文脈の項目を共用します。候補はすべて端末上のv5で検証します。元の学習データの出典と変更履歴は上記のとおりです。
