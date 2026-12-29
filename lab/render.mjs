// SPDX-License-Identifier: Apache-2.0
// One short-lived worker per voice. The original DSP and model paths stay isolated.
import {create} from './engine.mjs'
import {cases,normalize,TTS,ASR} from './core.mjs'
import Yomi from './voices/mame-tts/src/mame-yomi.js'
const enc=new TextEncoder()
const load=async path=>{
 const response=await fetch(new URL(path,import.meta.url))
 if(!response.ok)throw Error('データを取得できません。通信を確認してください。')
 return new Uint8Array(await response.arrayBuffer())
}
const model=path=>load('voices/'+path)
const wasm=async(path,env={})=>(await WebAssembly.instantiate(await model(path),env)).instance.exports
const reader=async()=>Yomi.load(await load('../demo/src/vendor/mame-yomi/mame-yomi.bin'))
const katakana=s=>s.replace(/[ぁ-ゖ]/g,c=>String.fromCharCode(c.charCodeAt(0)+96))
const simpleEnglish={mix:text=>text,constructor:{isEnglish:()=>false}}
async function reading(text){
 const line=text.trim().normalize('NFKC')
 const exact=cases.find(([display])=>display===line.replace(/[。!?]/g,''))
 if(exact)return exact[1]
 const result=/[\p{Script=Han}0-9a-zA-Z]/u.test(line)?
  (await reader()).read(line.replace(/(お腹が|おなかが)空(?=[いくき])/g,'$1す')).map(p=>p.r||(p.from==='kana'?p.c:'')).join(''):line
 const clean=normalize(result)
 if(!clean||/[\p{Script=Han}0-9a-zA-Z]/u.test(result))throw Error('日本語の短い文か、かなで入力してください。')
 if(clean.length>36)throw Error('読みを36文字以内にすると合成できます。')
 return clean
}
async function engine(id){
 if(id==='sano'){
  const {default:make}=await import('./voices/sanoTTS-jp/sano.mjs')
  const [m,weights]=await Promise.all([make(),model('sanoTTS-jp/saanotts-jp-v4-int8.bin')])
  if(weights.length!==654032)throw Error('sanoTTS-jp のモデルサイズが異なります。')
  m.HEAPU8.set(weights,m._model())
  if(!m._init())throw Error('sanoTTS-jp を初期化できませんでした。')
  return text=>{
   const n=m.ccall('run','number',['string'],[text])
   if(n<=0)throw Error('短いかなの文で試してください。')
   const pos=m._samples()>>2
   return m.HEAPF32.slice(pos,pos+n)
  }
 }
 if(id==='mame'||id==='original'){
  const [{default:Voice},read]=await Promise.all([import('./voices/mame-tts/src/chibi-tts-looped-cnn.js'),reader()])
  const phonemes=text=>Voice.sentences(read,text,simpleEnglish)[0]
  if(id==='mame'){
   const m=Voice.load(await model('mame-tts/models/chibi-tts-looped-cnn.bin'))
   return text=>m.synth(phonemes(text),{voice:1})
  }
  const lib=await import('./voices/chibi-runtime/chibi_tts.js')
  await lib.default()
  const data=await model('chibi-runtime/chibi-tts-int4.gguf')
  const at=lib.reserve(data.length)
  new Uint8Array(lib.wasm_memory().buffer,at,data.length).set(data)
  const m=lib.Synthesizer.from_reserved(),index=m.voices().indexOf('mio'),syms=m.symbols()
  if(index<0)throw Error('mio がありません。')
  const ids=Voice.SYM.map(s=>syms.indexOf(s))
  return text=>{
   const x=phonemes(text),mapped=x.ids.map(n=>ids[n])
   if(mapped.some(n=>n<0))throw Error('対応していない音素があります。')
   return m.synthesize(Uint32Array.from(mapped),Uint32Array.from(x.pitch),index,1,0,1,0,new Float32Array(),new Float32Array())
  }
 }
 if(['min','k30','full'].includes(id)){
  const {load:open}=await import('./voices/kome-tts/standalone/index.js')
  const file={min:'standalone/voice-16kb.lzma',k30:'voice/micro/voice-30kb.lzma',full:'ios/App/Data/voice.lzma'}[id]
  const k=await open({voice:await model('kome-tts/'+file),words:null})
  return text=>k.say(text).pcm
 }
 if(id==='tsubu'){
  const {default:Tsubu}=await import('./voices/tsubu-tts/src/engine.js')
  const ts=Tsubu.decodeVoice(await model('tsubu-tts/sasayaki.tsubu'))
  return text=>Tsubu.synth(ts,katakana(text))
 }
 if(id.startsWith('awa')){
  const env={}
  for(const n of ['sin','cos','exp','log','log10','pow','floor','round'])env['js_'+n]=Math[n]
  const e=await wasm('awa-tts/web/awa_tts.wasm',{env})
  const filename={awa:'2kb.k2fn',awa754:'754b.a5v2',awa500:'500b.a5hf',awa252:'252b.a26'}[id]
  const bytes=await model('awa-tts/web/models/awa-voice-'+filename)
  e.wasm_reset_all()
  const put=data=>{
   const p=e.wasm_alloc(data.length)
   new Uint8Array(e.memory.buffer,p,data.length).set(data)
   return p
  }
  if(!e.tts_load(put(bytes),bytes.length))throw Error('この声を開けません。')
  return text=>{
   e.wasm_reset()
   const n=e.tts_synth(put(enc.encode(katakana(text)+'\0')))
   if(n<=0)throw Error('読みをかなで入力してください。')
   return new Float32Array(e.memory.buffer,e.tts_pcm_ptr(),n).slice()
  }
 }
 if(id==='pico'){
  const {synthesize}=await import('./voices/Koyori-TTS-Pico/docs/engine.mjs')
  const bytes=await model('Koyori-TTS-Pico/speakers/koyori/model/pico.bin')
  return text=>synthesize(bytes,text)
 }
 if(id==='nano'){
  const e=await wasm('Koyori-TTS-Nano/nano.wasm',{wasi_snapshot_preview1:{
   proc_exit:()=>{throw Error('合成を停止しました。')},fd_close:()=>8,fd_seek:()=>8,fd_write:()=>8,fd_fdstat_get:()=>8
  }})
  e._initialize()
  return text=>{
   const bytes=enc.encode(text+'\0')
   new Uint8Array(e.memory.buffer,e.text(),bytes.length).set(bytes)
   const n=e.render()
   if(n<=0)throw Error('Nanoは64音素までです。短い文で試してください。')
   return new Int16Array(e.memory.buffer,e.pcm(),n).slice()
  }
 }
 if(id==='zero'){
  const e=await wasm('Koyori-TTS-Zero/zero.wasm')
  return text=>{
   const bytes=enc.encode(text+'\0\0')
   new Uint8Array(e.memory.buffer,e.input(),bytes.length).set(bytes)
   const n=e.render()
   if(n<=0)throw Error('Zeroで読めない文字があります。別のかなを試してください。')
   return Float32Array.from(new Uint8Array(e.memory.buffer,e.audio(),n),x=>(x-125)/125)
  }
 }
 throw Error('未対応のモデルです。')
}
export const prepare=id=>ASR[id]||TTS[id]?create(id):engine(id)
export const sampleRate=id=>id==='zero'?16000:id==='sano'?22050:24000
async function render({id,text,pcm,bench}){
 if(ASR[id]){
  const run=await prepare(id)
  const {value,ms,rtf,extent}=run(pcm)
  return {heard:value,ms,rtf,extent}
 }
 const kana=await reading(text)
 const rate=sampleRate(id)
 let ms,raw,extent
 const run=await prepare(id)
 const once=()=>{
  if(TTS[id]){
   const result=run(kana)
   ms=result.ms;raw=result.value;extent=result.extent
  }else{
   const begin=performance.now()
   raw=run(kana)
   ms=performance.now()-begin
  }
  return ms
 }
 once()
 if(bench)ms=[once(),once(),once()].sort((a,b)=>a-b)[1]
 if(!raw?.length||raw.length>rate*15)throw Error('短い文章でもう一度試してください。')
 const samples=raw instanceof Int16Array?Float32Array.from(raw,n=>n/32768):raw
 let peak=0,square=0
 for(const n of samples){peak=Math.max(peak,Math.abs(n));square+=n*n}
 if(!Number.isFinite(peak)||peak<0.00001)throw Error('音が生成されませんでした。')
 // Match loudness for playback, using one constant gain per clip.
 const rms=Math.sqrt(square/samples.length)
 const gain=Math.min(.93/peak,.107/rms,8)
 return {samples:bench?null:samples,rate,kana,peak,rms,gain,ms,extent,rtf:ms*rate/samples.length/1000}
}
self.onmessage=async({data})=>{
 try{
  const r=await render(data)
  self.postMessage(r,r.samples?[r.samples.buffer]:[])
 }catch(e){self.postMessage({error:String(e?.message||e)})}
}
