// kome-tts, the edition that carries its own readings: nothing of the system is used.
// Browsers, Node, Deno, Bun: anywhere with JavaScript and WebAssembly SIMD.
import Yomi from "./mame-yomi.js";
const enc = new TextEncoder(), dec = new TextDecoder();
const FILES = { wasm: "kome.wasm", yomi: "mame-yomi.lzma", voice: "voice-16kb.lzma", words: "words.lzma" };

async function file(name) {
  const url = new URL(name, import.meta.url);
  if (url.protocol === "file:") { const fs = "node:fs/promises"; return new Uint8Array(await (await import(/* @vite-ignore */ /* webpackIgnore: true */ fs)).readFile(url)); }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

// Which おう and えい are long: the rule of mame-tts's src/chibi-tts-looped-cnn.js.
const O = /[オコゴソゾトドノホボポモヨロヲョォ]/, E = /[エケゲセゼテデネヘベペメレェ]/, kana = e => /[ぁ-ヺー]/.test(e.c);
const joins = (a, b, o) => a === b || (o && ((kana(a) && kana(b) && a.c !== "の") || b.c === "日" || b.c === "除"));
/** Phrases of mame-yomi -> kana with ' where the pitch falls, / between phrases and _ for pauses. */
function marks(phrases) {
  return phrases.map((p, n) => {
    let s = "";
    for (let i = 0; i < p.kana.length; i++) {
      const c = p.kana[i], before = p.kana[i - 1] ?? "", o = c === "ウ" && O.test(before);
      const long = (o || (c === "イ" && E.test(before))) && !"ァィゥェォャュョヮ".includes(p.kana[i + 1] || "-") && joins(p.src[i - 1], p.src[i], o);
      s += (p.fall === i && i ? "'" : "") + (long ? "ー" : c);
    }
    if (p.fall === p.kana.length) s += "'";
    return (n ? (p.pause ? "_" : "/") : "") + s;
  }).join("");
}

/** files: bytes to use in place of the files next to this one ({ wasm, yomi, voice, words }); words: null = no English words. */
export async function load(files = {}) {
  const get = async k => files[k] === undefined ? file(FILES[k]) : files[k];
  const [wasm, yomi, voice, words] = await Promise.all(["wasm", "yomi", "voice", "words"].map(get));
  const x = (await WebAssembly.instantiate(wasm, {})).instance.exports;
  const put = b => { const p = x.alloc(b.length); new Uint8Array(x.memory.buffer, p, b.length).set(b); return [p, b.length]; };
  const answer = () => new Uint8Array(x.memory.buffer, x.answer(), x.answer_len()).slice(), said = () => dec.decode(answer());
  const must = (ok, what) => { if (!ok) throw new Error(`${what} could not be opened`); };
  must(x.unpacked(...put(yomi)), "the reading model");
  const reader = Yomi.load(answer());
  must(x.open_voice(...put(voice)), "the voice");
  if (words) must(x.open_words(...put(words)), "the English words");
  return {
    sampleRate: 24000,
    /** another voice file of voice/micro */
    openVoice(b) { must(x.open_voice(...put(b)), "the voice"); },
    /** a text -> its sentences, English words in kana */
    sentences(t) { x.split(...put(enc.encode(t))); return said().split("\n").filter(Boolean); },
    /** a sentence -> its reading with accents */
    reading: s => marks(Yomi.phrases(reader.read(s))),
    /** a sentence -> { pcm: Float32Array, reading }; give a reading of your own to correct it */
    say(s, { speed = 1, reading = this.reading(s) } = {}) {
      const n = x.say(...put(enc.encode(s.replace(/\n/g, " ") + "\n" + reading)), speed), r = said();
      if (!n) throw new Error(r || "nothing to read");
      return { pcm: new Float32Array(x.memory.buffer, x.sound(), n).slice(), reading: r };
    },
    /** a whole text -> Float32Array, 0.2 s between sentences */
    speak(t, options = {}) {
      const list = this.sentences(t).map(s => this.say(s, { speed: options.speed }).pcm), gap = 4800;
      const all = new Float32Array(list.reduce((a, p) => a + p.length + gap, -gap * (list.length > 0)));
      let at = 0;
      for (const p of list) { all.set(p, at); at += p.length + gap; }
      return all;
    },
  };
}

/** Float32Array -> the bytes of a WAV file (24 kHz, 16 bits) */
export function wav(pcm) {
  const b = new Uint8Array(44 + pcm.length * 2), v = new DataView(b.buffer);
  b.set(enc.encode("RIFF"), 0); v.setUint32(4, 36 + pcm.length * 2, true); b.set(enc.encode("WAVEfmt "), 8); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 24000, true); v.setUint32(28, 48000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); b.set(enc.encode("data"), 36); v.setUint32(40, pcm.length * 2, true);
  pcm.forEach((s, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 32767, true));
  return b;
}
