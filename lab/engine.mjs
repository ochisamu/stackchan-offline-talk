// SPDX-License-Identifier: Apache-2.0
import {ASR,TTS,normalize,edit,cases,mean,r2,median,resample} from './core.mjs'
const asset=path=>new URL(path,import.meta.url)
const load=async file=>{
 const res=await fetch(asset(file))
 if(!res.ok)throw new Error('モデルの取得に失敗しました ('+res.status+')')
 return new Uint8Array(await res.arrayBuffer())
}
const lab='assets/',room='../demo/r113/',old='../demo/models/'
export async function create(id){
 const asr=ASR[id],meta=asr||TTS[id]
 if(!meta)throw Error('未対応の構成です')
 const ralomi=id==='ralomi'
 const k=ralomi?id:asr?(id==='12'?'q3':'q4'):id
 const make=(await import(asset(lab+k+'.mjs'))).default
 const parts=ralomi?[lab+'ralomi.espdl']:asr?[id==='12'?room+'asr.bin':lab+'asr'+id+'.bin']:
  [id==='kome'?room+'mio.bin':id==='chibi'?lab+'chibi-mio.bin':old+'210000.bin',room+'833000.bin',...(id==='kome'?[]:[old+'9b0000.bin'])]
 const [m,...buffers]=await Promise.all([make(),...parts.map(load)])
 if(ralomi){
  const [a]=buffers
  if(a.length!==meta.bytes)throw Error('Ralomiのサイズが異なります')
  // The compiled offsets refer to a single ESP-DL graph.
  const digest=await crypto.subtle.digest('SHA-256',a)
  if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')!=='80db75b2ed89e74948eeac0259919ea5a49cd684d5f14c7c94d5aee5a0c4323c')throw Error('Ralomiの形式が異なります')
  m.HEAPU8.set(a,m._model())
 }else if(asr){
  const [a]=buffers
  if(a.length!==meta.bytes||new DataView(a.buffer).getUint32(0,true)!==0x31424843)throw Error('ASRの形式が異なります')
  const dst=m._reserve_model(a.length-32)
  if(!dst)throw Error('認識用のメモリ不足です')
  m.HEAPU8.set(a.subarray(32),dst)
 }else{
  if(buffers[0].length+(buffers[2]?.length||0)!==meta.bytes)throw Error('音響モデルのサイズが異なります')
  buffers.forEach((bytes,i)=>m.FS.writeFile(['210000.bin','833000.bin','9b0000.bin'][i],bytes))
 }
 const init=m._init()
 if(init!==(asr?.depth??1))throw Error('モデルを初期化できませんでした')
 if(!asr)for(const f of ['210000.bin','833000.bin','9b0000.bin'].slice(0,parts.length))m.FS.unlink(f)
 const loaded=m._extent(),allocated=m._live()
 const run=input=>{
  let ms,value
  if(asr){
   if(!input.length||input.length>192000)throw Error('12秒以内の音声を選んでください')
   m.HEAPF32.set(input,m._samples()>>2)
   const start=performance.now()
   const ptr=m._run(input.length)
   ms=performance.now()-start
   if(!ptr)throw Error('認識に失敗しました')
   value=m.UTF8ToString(ptr)
  }else{
   const start=performance.now()
   const n=m.ccall('run','number',['string'],[input])
   ms=performance.now()-start
   if(n<=0)throw Error('合成できませんでした。文を短くしてください')
   const pos=m._samples()>>1
   value=m.HEAP16.slice(pos,pos+n)
  }
  const duration=asr?input.length/16:value.length/24
  return {value,ms,duration,rtf:ms/duration,extent:m._extent(),allocated,loaded}
 }
 return run
}
export async function bench(ids,report){
 const results={},clips=[]
 // Every recognizer gets identical PCM. Synthesis is timed without playback.
 const voices=ids.some(id=>ASR[id])?Object.keys(TTS):ids
 for(const id of [...voices,...ids.filter(id=>ASR[id])]){
  report(id,0,1)
  const run=await create(id),isVoice=!!TTS[id]
  const tasks=isVoice?cases.map(([,text],i)=>({text,input:text,i,voice:id})):clips
  const rounds=isVoice?3:2
  run(tasks[0].input)
  const records=[]
  for(const [j,item] of tasks.entries()){
   const times=[]
   let row
   for(let pass=0;pass<rounds;pass++){
    row=run(item.input)
    times.push(row.ms)
   }
   const {value,duration,extent,loaded,allocated}=row
   const sample={i:item.i,voice:item.voice,duration:r2(duration),ms:r2(median(times)),times:times.map(r2)}
   if(isVoice)clips.push({...item,input:resample(value)})
   else{
    sample.heard=value
    sample.errors=edit(item.text,normalize(value))
   }
   records.push(sample)
   report(id,j+1,tasks.length)
   const r=results[id]={records,extent,allocated,loaded}
   r.ms=r2(mean(records.map(x=>x.ms)))
   r.rtf=+(r.ms/mean(records.map(x=>x.duration))).toFixed(4)
   if(!isVoice){
    r.errors=records.reduce((n,x)=>n+x.errors,0)
    r.chars=records.reduce((n,x)=>n+cases[x.i][1].length,0)
    r.matches=records.filter(x=>!x.errors).length
   }
  }
 }
 return results
}
