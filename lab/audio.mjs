// SPDX-License-Identifier: Apache-2.0
import {ASR,TTS,cases,normalize,resample,edit} from './core.mjs'
const $=id=>document.getElementById(id)
const el=(type,text,cls)=>{
 const node=document.createElement(type)
 if(cls)node.className=cls
 if(text)node.textContent=text
 return node
}
const button=(text,action)=>{
 const b=el('button',text)
 b.type='button';b.onclick=action
 return b
}
const timing=x=>x.ms.toFixed(2)+' ms　RTF '+x.rtf.toFixed(4)
let yomi
async function convert(input){
 const str=input.trim().normalize('NFKC')
 const preset=cases.find(([t])=>t===str.replace(/[。！？!?]/g,''))
 if(preset)return preset[1]
 let raw=str
 if(/[\p{Script=Han}0-9a-zA-Z]/u.test(raw)){
  if(!yomi){
   const root='../demo/src/vendor/mame-yomi/'
   const [mod,response]=await Promise.all([import(root+'mame-yomi.js'),fetch(root+'mame-yomi.bin')])
   if(!response.ok)throw Error('読みデータを取得できません。かなでも試せます。')
   yomi=mod.default.load(new Uint8Array(await response.arrayBuffer()))
  }
  const parts=yomi.read(raw)
  raw=parts.map(p=>p.r||(p.from==='kana'?p.c:'')).join('')
 }
 const value=normalize(raw)
 if(!value||value.length>36||/[\p{Script=Han}0-9a-zA-Z]/u.test(raw))throw Error('読みが36文字以内の短い日本語を入力してください。')
 return value
}
function wave(samples){
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
 svg.setAttribute('viewBox','0 0 360 70')
 svg.setAttribute('preserveAspectRatio','none')
 svg.setAttribute('aria-hidden','true')
 svg.classList.add('wave')
 const path=document.createElementNS(svg.namespaceURI,'path')
 let d=''
 for(let i=0;i<120;i++){
  let peak=0
  for(let j=Math.floor(i*samples.length/120);j<(i+1)*samples.length/120;j++)peak=Math.max(peak,Math.abs(samples[j]))
  const h=1+32*Math.sqrt(peak/32768)
  d+='M'+(i*3+1.5)+' '+(35-h)+'v'+(h*2)
 }
 path.setAttribute('d',d);path.setAttribute('stroke','currentColor');path.setAttribute('stroke-width','2')
 svg.append(path)
 return svg
}
function panel(i,name){
 const box=el('section',null,'output '+(i?'b':'a'))
 const title=el('h3')
 title.append(el('span',i?'B':'A','badge'),name)
 box.append(title)
 return box
}
export function initAudio({getPair,measure,handle,error,lock}){
 let ctx,source,recording,sample,pending=0
 function context(){
  ctx??=new AudioContext()
  if(ctx.state==='suspended')ctx.resume().catch(handle)
  return ctx
 }
 function stop(){
  if(source){source.stop();source=null}
 }
 function play(pcm,rate,b){
  try{
   const wasPlaying=source?.button===b
   stop()
   if(wasPlaying)return
   const c=context(),buf=c.createBuffer(1,pcm.length,rate)
   buf.getChannelData(0).set(pcm instanceof Int16Array?Float32Array.from(pcm,x=>x/32768):pcm)
   const node=c.createBufferSource()
   const label=b.textContent
   node.buffer=buf;node.connect(c.destination)
   node.button=b
   node.onended=()=>{node.disconnect();b.textContent=label;if(source===node)source=null}
   b.textContent='■ 停止'
   source=node;node.start()
  }catch(e){handle(e)}
 }
 function clearSample(){
  stop();sample=null;$('sample').hidden=true;$('texts').replaceChildren()
  $('sampleName').textContent='';$('file').value='';$('truth').value=''
 }
 function score(){
  const input=$('truth').value.normalize('NFKC').trim()
  const answer=normalize(input)
  for(const box of $('texts').children){
   const grade=box.querySelector('.grade')
   const heard=normalize(box.querySelector('.heard').dataset.heard)
   const count=edit(answer,heard)
   grade.textContent=!input?'':(!answer||/[^ぁ-ゖァ-ヶー、。！？!?・\s]/u.test(input))?'正解はかなで入力してください。':
    count?'誤り '+count+' 字 ／ 正解 '+answer.length+' 字　CER '+(100*count/answer.length).toFixed(1)+'%':'全文一致　CER 0%'
  }
 }
 $('truth').oninput=score
 async function recognize(){
  stop()
  if(!sample)return
  const ids=getPair().map(([a])=>a)
  $('texts').replaceChildren()
  try{
   const results=await measure({cmd:'run',ids,input:sample})
   ids.forEach((id,i)=>{
    const r=results[id],box=panel(i,ASR[id].name+' · '+ASR[id].note)
    const heard=el('p',r.value||'（聞き取れませんでした）','heard')
    heard.dataset.heard=r.value
    box.append(heard,el('strong',null,'grade'),el('p',timing(r)))
    $('texts').append(box)
   })
   score()
  }catch(e){handle(e)}
 }
 async function setSample(data,name,answer=''){
  sample=data
  $('truth').value=answer
  $('sample').hidden=false
  $('sampleName').textContent=name+'　'+(data.length/16000).toFixed(2)+' 秒'
  await recognize()
 }
 $('forget').onclick=clearSample
 $('again').onclick=recognize
 $('listen').onclick=()=>play(sample,16000,$('listen'))
 function clearClips(){
  stop();$('clips').replaceChildren();$('reading').textContent=''
 }
 $('sentence').oninput=clearClips
 for(const [text] of cases)$('examples').append(button(text,()=>{
  clearClips();$('sentence').value=text
 }))
 $('speak').onsubmit=async e=>{
  e.preventDefault()
  clearClips();error()
  const input=$('sentence').value
  const ticket=++pending
  try{
   context()
   const kana=await convert(input)
   if(ticket!==pending||input!==$('sentence').value)return
   $('reading').textContent='読み　'+kana
   const ids=getPair().map(([,t])=>t)
   const results=await measure({cmd:'run',ids,input:kana})
   ids.forEach((id,i)=>{
    const r=results[id],box=panel(i,TTS[id].name)
    const controls=el('div',null,'actions')
    const listen=button('▶ 再生',()=>play(r.value,24000,listen))
    controls.append(listen,button('この声で認識を比較',async()=>{
     await setSample(resample(r.value),'mio · '+TTS[id].name,kana)
     $('texts').scrollIntoView({block:'nearest'})
    }))
    box.append(wave(r.value),controls,el('p',(r.duration/1000).toFixed(2)+' 秒　'+timing(r)))
    $('clips').append(box)
   })
   if(ids[0]===ids[1])$('reading').textContent+='　同じ TTS のため、音声と測定値は共通です。'
  }catch(e){handle(e)}
 }
 async function decode(file,name,ticket){
  if(file.size>12*1024*1024)throw Error('12 MiB 以下の音声を選んでください。')
  const buf=await context().decodeAudioData(await file.arrayBuffer())
  if(buf.duration>12||buf.duration<.15)throw Error('0.15〜12秒の音声を使ってください。')
  const offline=new OfflineAudioContext(1,Math.ceil(buf.duration*16000),16000)
  const node=offline.createBufferSource()
  node.buffer=buf;node.connect(offline.destination);node.start()
  const pcm=await offline.startRendering()
  if(ticket===pending)await setSample(pcm.getChannelData(0).slice(),name)
 }
 $('fileBtn').onclick=()=>{stop();$('file').click()}
 $('file').onchange=async()=>{
  const file=$('file').files[0]
  if(!file)return
  clearSample();error()
  try{await decode(file,'ファイル',++pending)}
  catch(e){handle(e.name==='EncodingError'?Error('音声を開けません。短い WAV などを試してください。'):e)}
 }
 function finish(discard=false){
  if(!recording)return
  const {stream,recorder,timer}=recording
  clearInterval(timer)
  if(discard)recorder.onstop=null
  recording=null
  if(recorder.state!=='inactive')recorder.stop()
  stream.getTracks().forEach(t=>t.stop())
  $('mic').textContent='録音する';$('mic').classList.remove('on')
  $('recording').textContent=''
  lock(false)
 }
 $('mic').onclick=async()=>{
  if(recording){finish();return}
  clearSample();error()
  const ticket=++pending
  let stream
  try{
   if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)throw Error('録音を利用できません。音声ファイルを選んでください。')
   context()
   stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}})
   if(ticket!==pending){stream.getTracks().forEach(t=>t.stop());return}
   const recorder=new MediaRecorder(stream),chunks=[]
   recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
   recorder.onerror=()=>{finish(true);error('録音に失敗しました。')}
   recorder.onstop=async()=>{
    if(recording?.recorder===recorder)finish()
    if(ticket!==pending)return
    try{await decode(new Blob(chunks,{type:recorder.mimeType}),'マイク録音',ticket)}
    catch(e){handle(e)}
   }
   recorder.start()
   const start=performance.now()
   const timer=setInterval(()=>{
    const elapsed=(performance.now()-start)/1000
    $('recording').textContent='録音中　'+elapsed.toFixed(1)+' 秒'
    if(elapsed>11.4)finish()
   },100)
   recording={recorder,stream,timer}
   lock(true);$('mic').textContent='停止して認識';$('mic').classList.add('on')
  }catch(e){
   stream?.getTracks().forEach(t=>t.stop())
   error(e.name==='NotAllowedError'?'マイクの利用が許可されていません。':e.message)
  }
 }
 function leave(){pending++;finish(true);stop()}
 window.addEventListener('pagehide',leave)
 document.addEventListener('visibilitychange',()=>{if(document.hidden)leave()})
 function changed(old,next){
  if(next.some((c,i)=>old[i][1]!==c[1]))clearClips()
  if(next.some((c,i)=>old[i][0]!==c[0]))$('texts').replaceChildren()
 }
 return {stop,leave,changed}
}
