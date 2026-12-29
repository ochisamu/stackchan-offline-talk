# sanoTTS-jp v4 INT8

[Release v1.0.0](https://github.com/ayutaz/sanoTTS-jp/releases/tag/v1.0.0) • [C sources](https://github.com/ayutaz/sanoTTS-jp/tree/f427b1e6bf743965c9b033d43fdf84b56f8f7543/csrc) ([MIT](LICENSE)). The file saanotts-jp-v4-int8.bin is unmodified. Run `bash build.sh` with the Emscripten environment active to rebuild the kana-to-PCM adapter (bridge.c) and WebAssembly module.

[Model terms](LICENSE-MODEL.md) • [Voice output terms](../../../demo/licenses/VOICE_TERMS.md) • [Upstream notices](NOTICE.md) • [Apache-2.0](LICENSE-APACHE-2.0.txt)

The code license does not cover the model or output audio. Recipients and redistributors must carry forward the attribution, usage restrictions and corpus terms in §§3.1–3.3 of LICENSE-MODEL.md.

```
This model was distilled from a piper-plus teacher model.
sanoTTS-jp — https://github.com/ayutaz/sanoTTS-jp

つくよみちゃんコーパス
  本ソフトウェアの音声合成には、フリー素材キャラクター「つくよみちゃん」
  （© 夢前黎）が無料公開している音声データを使用しています。
  https://tyc.rei-yumesaki.net/material/corpus/

教師 base の学習に使用した音声コーパス
（⚠️ 改変あり: いずれも音声合成モデルの学習に使用しています）:
  - LibriTTS-R (en) — Koizumi et al., 2023 — CC BY 4.0
      素材:       https://www.openslr.org/141/
      ライセンス: https://creativecommons.org/licenses/by/4.0/
  - CML-TTS (es / fr / pt) — freds0 et al. — CC BY 4.0
      素材:       https://github.com/freds0/CML-TTS-Dataset
      ライセンス: https://creativecommons.org/licenses/by/4.0/
  - AISHELL-3 (zh) — Shi et al., 2020 — Apache-2.0
      素材:       https://www.aishelltech.com/aishell_3
      ライセンス: https://www.apache.org/licenses/LICENSE-2.0
  上記 3 素材は現状のまま (AS IS) 提供され、明示・黙示を問わず保証はありません。
```
