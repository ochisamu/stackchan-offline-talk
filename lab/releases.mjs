// SPDX-License-Identifier: Apache-2.0
// First release of each configuration, or upstream model commit when untagged.
// For the standalone and experimental builds use this project's first publication.
const sources={
 'sano':["2026-09-11T15:02:27Z","https://github.com/ayutaz/sanoTTS-jp/releases/tag/v1.0.0","v1.0.0"],
 'ralomi':["2026-10-18T09:02:11Z","https://huggingface.co/ayousanz/ralomi/commit/2f9f750bea1009a6766b93a1e03318213245a2f6","ESP32-S3 版"],
 'original':["2026-12-19T07:42:22Z","https://huggingface.co/simulacra-inc/chibi-tts/commit/dbf18c4be44f3f77beb3187d861aacb60336462f","GGUF 版"],
 'chibi':["2026-12-21T21:55:11Z","https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.3.0","v0.3.0"],
 '46':["2026-12-22T16:03:56Z","https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.5.0","v0.5.0"],
 'nano':["2026-12-23T06:24:09Z","https://github.com/yossy79/Koyori-TTS-Nano/releases/tag/v2.0.0","v2.0.0"],
 '12':["2026-12-23T07:32:50Z","https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.7.0","v0.7.0"],
 'mame':["2026-12-26T06:40:21Z","https://github.com/shunmoridev/mame-tts/commit/7db43f451ad044f96ad9dd376e3d81fab4112afe","モデル収録"],
 'hybrid':["2026-12-26T14:40:42Z","https://github.com/ochisamu/stackchan-offline-talk/releases/tag/v0.9.0","v0.9.0"],
 'full':["2026-12-27T02:05:31Z","https://github.com/satoru-net/kome-tts/commit/0684ac13094582b34bfc32a26fa6411a8a94f2a9","モデル収録"],
 'k30':["2026-12-27T04:36:05Z","https://github.com/satoru-net/kome-tts/commit/235e6171c5c5b4585e4ecd14c451ff78b912d359","モデル収録"],
 'min':["2026-12-27T04:36:05Z","https://github.com/satoru-net/kome-tts/commit/235e6171c5c5b4585e4ecd14c451ff78b912d359","モデル収録"],
 'pico':["2026-12-27T15:22:44Z","https://github.com/yossy79/Koyori-TTS-Pico/commit/ec789af7d6cfe9779dca9f695d8be30aee642ce1","モデル収録"],
 'awa':["2026-12-27T16:02:38Z","https://github.com/sizumita/awa-tts/commit/96ab0d7fe65dd434f586c84e0bf3c867157da5c0","モデル収録"],
 'awa754':["2026-12-28T00:22:08Z","https://github.com/sizumita/awa-tts/commit/9500af02f3c6d7047eee6002b3ea58826f73d630","モデル収録"],
 'zero':["2026-12-28T04:52:31Z","https://github.com/yossy79/Koyori-TTS-Zero/commit/e86a5df69f5b4d5aa1c89c672a30d47b666fde8a","モデル収録"],
 'awa500':["2026-12-28T09:46:22Z","https://github.com/sizumita/awa-tts/commit/cb7086c5cc52079a0382aaed4d91ced353202828","モデル収録"],
 'tsubu':["2026-12-28T11:16:53Z","https://github.com/852wa/tsubu-tts/commit/aff8c6dca8f4094919c431901ad62fe468e97e73","モデル収録"],
 'awa252':["2026-12-29T03:57:03Z","https://github.com/sizumita/awa-tts/commit/16c41d581b0d472820c333c75b09c6c023b137b8","モデル収録"],
 'kome':["2026-12-29T05:02:24Z","https://github.com/ochisamu/stackchan-offline-talk/commit/a0736b19912542a75cb67616093747cd2feca89d","試作113・Web公開"],
 '4':["2026-12-29T06:59:59Z","https://github.com/ochisamu/stackchan-offline-talk/commit/2c2d0795063f2cad7c94c014a8c08b09e6209eac","単独・試作版のWeb公開"],
 '6':["2026-12-29T06:59:59Z","https://github.com/ochisamu/stackchan-offline-talk/commit/2c2d0795063f2cad7c94c014a8c08b09e6209eac","単独・試作版のWeb公開"],
 '9':["2026-12-29T06:59:59Z","https://github.com/ochisamu/stackchan-offline-talk/commit/2c2d0795063f2cad7c94c014a8c08b09e6209eac","単独・試作版のWeb公開"],
 '49':["2026-12-29T06:59:59Z","https://github.com/ochisamu/stackchan-offline-talk/commit/2c2d0795063f2cad7c94c014a8c08b09e6209eac","単独・試作版のWeb公開"]
}
export function release(id){
 const [instant,url,label]=sources[id]
 const epoch=Date.parse(instant)
 return {epoch,date:new Date(epoch+9*3600000).toISOString().slice(0,10),url,label}
}
