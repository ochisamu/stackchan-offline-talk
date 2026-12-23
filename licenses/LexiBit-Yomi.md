# LexiBit-Yomi Fast / K151

[LexiBit-Yomi Fast](https://huggingface.co/sizumita/lexibit-yomi/tree/ac6cfde9934783454336e2fcd4140cc0d0b019bf) by sizumita. Model weights and lexicon licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [the original NOTICE](LexiBit-Yomi-NOTICE.txt) for source attributions. The file list in that notice describes the upstream distribution.

Changes by ochisamu for StackChan Offline Talk v0.4.0: used the Fast teacher on the chibi-tts corpus (CC0) to train a kana-only convolutional student, quantized and packed its weights, and extracted pitch and phrase labels for matching captions. The student weights (first 174,952 bytes of 833000.bin) and the derived caption labels (overrides in stackchan/chibi/lexibit/lex.inc, embedded in the app) are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The original lexicon, teacher weights and WebAssembly/JavaScript runtime are not included.

[Source and measurements](https://github.com/ochisamu/stackchan-offline-talk/tree/v0.4.0/stackchan/chibi/lexibit)

StackChan Offline Talk v0.6.0 also uses [sizumita's 2026-12-22 Fast revision](https://huggingface.co/sizumita/lexibit-yomi/tree/807f1885c333020bd889d24b43977377ea508c95) for the pitch and boundary labels of 「三本だよ。」. These labels were converted to the same compact format under CC BY-SA 4.0. See the [additional upstream notice](LexiBit-Yomi-20261222-NOTICE.txt). The other 170 labels and the student weights are unchanged. See the [updated upstream NOTICE](https://huggingface.co/sizumita/lexibit-yomi/blob/807f1885c333020bd889d24b43977377ea508c95/NOTICE.txt). The K151 C++ frontend implements a limited subset of the long vowel and spacing behavior for phonetic kana.
